"""Live-model evaluation on manually selected KB fragments. Not a RAG benchmark."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import math
import re
import time
from zipfile import ZipFile

from agent.dates import validate_fragment
from agent.service import LegalAgent
from legal_types import DateCondition, Fragment, Message
from agent.checkpoints import atomic_replace
from agent.llm_client import ProxyLLM, ModelConfig, ModelError


class FixtureRetriever:
    """Fixed evidence supplied by a test author; no real search is performed."""
    def __init__(self, fragments):
        self.fragments = fragments

    def search(self, query, filters, top_k=8):
        return self.fragments[:top_k]


def load_cases(materials, suite_path):
    materials, suite_path = Path(materials).resolve(), Path(suite_path)
    suite = json.loads(suite_path.read_text(encoding='utf-8'))
    with (materials / 'demo_questions.csv').open(encoding='utf-8-sig', newline='') as stream:
        questions = {r['id']: r['question'] for r in csv.DictReader(stream)}
    documents = {}
    kb = (materials / 'knowledge-base').resolve()
    archive = materials / 'knowledge-base.zip'
    if not kb.is_dir() and not archive.is_file():
        raise FileNotFoundError('Expected materials/knowledge-base.zip or unpacked materials/knowledge-base')
    for key, metadata in suite['documents'].items():
        path = (kb / metadata['file']).resolve()
        if not path.is_relative_to(kb):
            raise ValueError('Fixture path must stay within the knowledge base')
        if kb.is_dir():
            text = path.read_text(encoding='utf-8-sig')
        else:
            # Read named members directly, without extracting archive paths.
            with ZipFile(archive) as zipped:
                text = zipped.read(metadata['file']).decode('utf-8-sig')
        documents[key] = metadata, text
    cases = []
    seen = set()
    for raw in suite['cases']:
        if raw['id'] in seen:
            raise ValueError('Duplicate evaluation ID')
        seen.add(raw['id'])
        fragments = []
        for entry in raw['contexts']:
            key, clause = entry['document'], entry.get('clause')
            metadata, text = documents[key]
            if clause:
                match = re.search(r'(?m)^' + re.escape(clause) + r'\.\s+[^\n]+', text)
                if not match:
                    raise ValueError(f'Missing fixture clause: {key}/{clause}')
                text = match.group(0)
            fragment = Fragment(chunk_id=key + (':' + clause if clause else ':full'),
                document_id=key, title=metadata['file'].removesuffix('.txt'), text=text,
                clause=clause, contract_id=metadata.get('contract_id'), counterparty=metadata.get('counterparty'),
                revision=metadata.get('revision'), valid_from=metadata.get('valid_from'), valid_to=metadata.get('valid_to'),
                amends_document_id=metadata.get('amends_document_id'),
                amended_clauses=tuple(metadata.get('amended_clauses', [])),
                date_conditions=tuple(DateCondition(**c) for c in metadata.get('date_conditions', [])))
            validate_fragment(fragment)
            fragments.append(fragment)
        question = questions[raw['demo_id']] if 'demo_id' in raw else raw['question']
        cases.append({**raw, 'question': question, 'fragments': fragments})
    return cases


def prepare_manifest(cases):
    return {'mode': 'prepared_not_executed', 'manual_review_required': True,
            'note': 'Contexts are manually selected. No model or search quality has been measured.',
            'cases': [{'id': c['id'], 'context_characters': sum(len(f.text) for f in c['fragments']),
                       'source_hashes': {f.chunk_id: hashlib.sha256(f.text.encode('utf-8')).hexdigest()
                                         for f in c['fragments']},
                       'review_reference': c['review']} for c in cases]}


class CountingModel:
    def __init__(self, model):
        self.model, self.stages = model, []
        self.errors = []
        self.trace = []
        self.config = getattr(model, 'config', None)

    def complete_with_deadline(self, stage, payload, deadline):
        self.stages.append(stage)
        event = {'stage': stage, 'input': copy.deepcopy(payload)}
        self.trace.append(event)
        started = time.monotonic()
        method = getattr(self.model, 'complete_with_deadline', None)
        try:
            result = method(stage, payload, deadline) if callable(method) else self.model.complete(stage, payload)
            event['output'] = copy.deepcopy(result)
            return result
        except Exception as exc:
            error = {'stage': stage, 'error_class': type(exc).__name__}
            # The production client uses fixed messages, never provider bodies or keys.
            if isinstance(exc, ModelError):
                error['message'] = str(exc)
            self.errors.append(error)
            event['error'] = error
            raise
        finally:
            event['elapsed_seconds'] = time.monotonic() - started


def evaluate_case(case, model, deadline=None):
    measured = CountingModel(model)
    agent = LegalAgent(FixtureRetriever(case['fragments']), measured)
    started = time.monotonic()
    result = agent.answer(case['question'], [Message(**m) for m in case.get('history', [])], deadline=deadline)
    ids = {f.document_id for f in result.sources}
    flags = {'expected_status': result.status in case['accepted_statuses'],
             'expected_sources': set(case.get('expected_document_ids', [])) <= ids,
             'no_forbidden_pattern': not any(re.search(p, result.answer, re.I)
                                            for p in case.get('forbidden_patterns', []))}
    return {'id': case['id'], 'elapsed_seconds': time.monotonic() - started,
            'logical_model_calls': len(measured.stages), 'stages': measured.stages,
            'model_errors': measured.errors,
            'trace': measured.trace,
            'question': case['question'], 'result': result.to_dict(), 'heuristic_flags': flags,
            'review_reference': case['review'], 'manual_verdict': None,
            'source_hashes': {f.chunk_id: hashlib.sha256(f.text.encode('utf-8')).hexdigest()
                              for f in case['fragments']}}


def save_report(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    atomic_replace(temporary, output)


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--materials', type=Path, default=root / 'materials')
    parser.add_argument('--suite', type=Path, default=root / 'tests' / 'fixtures' / 'evaluation' / 'cases.json')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--case', help='Comma-separated case IDs')
    parser.add_argument('--output', type=Path, default=root / 'local' / 'eval' / 'report.json')
    parser.add_argument('--time-budget', type=float, default=1050)
    args = parser.parse_args()
    if not math.isfinite(args.time_budget) or args.time_budget <= 0:
        parser.error('--time-budget must be positive')
    cases = load_cases(args.materials, args.suite)
    if args.case:
        requested = set(args.case.split(','))
        unknown = requested - {c['id'] for c in cases}
        if unknown:
            parser.error('Unknown case IDs: ' + ', '.join(sorted(unknown)))
        cases = [c for c in cases if c['id'] in requested]
    report = prepare_manifest(cases)
    if args.prepare_only:
        save_report(report, args.output)
        print(f'Prepared {len(cases)} cases; no model calls. Report: {args.output}')
        return
    model = ProxyLLM(ModelConfig.from_env())
    report['mode'] = 'real_model_with_fixed_contexts'
    report['model'] = model.config.model
    report['generation_config'] = {key: getattr(model.config,key) for key in
        ('temperature','max_tokens','response_format','enable_thinking')}
    report['code_hashes'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((root/'backend').rglob('*.py'))}
    report['results'] = []
    report['unprocessed_ids'] = [c['id'] for c in cases]
    save_report(report, args.output)
    deadline = time.monotonic() + args.time_budget
    for case in cases:
        if time.monotonic() >= deadline:
            break
        try:
            record = evaluate_case(case, model, deadline)
        except Exception as exc:
            record = {'id': case['id'], 'technical_error_class': type(exc).__name__, 'manual_verdict': None}
        report['results'].append(record)
        report['unprocessed_ids'].remove(case['id'])
        save_report(report, args.output)
        print(f"Processed {case['id']}; manual review required")
    print(f'Report: {args.output}')


if __name__ == '__main__':
    main()

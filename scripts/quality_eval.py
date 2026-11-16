"""Repeatable live RAG evaluation. Local content checks are NOT an official score.

Opt-in output includes questions, retrieved document text and model responses.
No credentials, HTTP headers or raw provider errors are recorded.
"""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import re
import time

from agent.config import AgentConfig
from agent.factory import close_retriever
from agent.llm_client import ModelConfig, ProxyLLM
from agent.service import LegalAgent
from rag.factory import create_retriever
from rag.clients import ProxyClient
from rag.config import ProxyConfig
from scripts.evaluate_agent import CountingModel, save_report
from scripts.quality_report import refresh


class TracedRetriever:
    def __init__(self, retriever):
        self.retriever, self.trace = retriever, []

    def search_with_deadline(self, query, filters, top_k, deadline):
        event = {'query': query, 'filters': asdict(filters), 'top_k': top_k}
        self.trace.append(event)
        started = time.monotonic()
        try:
            found = self.retriever.search_with_deadline(query, filters, top_k, deadline)
            event['fragments'] = [asdict(f) for f in found]
            return found
        except Exception as exc:
            event['error_class'] = type(exc).__name__
            raise
        finally:
            event['elapsed_seconds'] = time.monotonic() - started


class TracedRagModels:
    def __init__(self, models):
        self.models, self.trace = models, []

    def _call(self, name, *args):
        event = {'operation': name}
        self.trace.append(event)
        started = time.monotonic()
        try:
            result = getattr(self.models, name)(*args)
            event['ok'] = True
            return result
        except Exception as exc:
            event.update(ok=False, error_class=type(exc).__name__)
            raise
        finally:
            event['elapsed_seconds'] = time.monotonic()-started

    def embed(self, texts, deadline):
        return self._call('embed', texts, deadline)

    def rerank(self, query, texts, top_n, deadline):
        return self._call('rerank', query, texts, top_n, deadline)


def content_check(result, check):
    text = re.sub(r'\s+', ' ', result.answer.casefold())
    units = {name: bool(re.search(pattern, text)) for name, pattern in check['units'].items()}
    forbidden = [p for p in check.get('forbidden', []) if re.search(p, text)]
    status_ok = result.status in check.get('statuses', ['answered', 'partial'])
    return {'units': units, 'status_ok': status_ok, 'forbidden_matches': forbidden,
            'pass': status_ok and all(units.values()) and not forbidden,
            'unnecessary_clarification': bool(result.missing_information) and not check.get('allow_clarification', False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--questions', type=Path, default=Path('materials/demo_questions.csv'))
    parser.add_argument('--checks', type=Path, default=Path('tests/fixtures/evaluation/public_checks.json'))
    parser.add_argument('--ids', help='Comma-separated IDs, otherwise all questions')
    parser.add_argument('--question-timeout', type=float, default=90)
    parser.add_argument('--top-k', type=int, help='Explicit context-size experiment; production default unchanged')
    parser.add_argument('--citation-anchors', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--thinking', choices=('true','false'), help='Controlled Nemotron reasoning experiment')
    parser.add_argument('--max-tokens', type=int)
    args = parser.parse_args()
    with args.questions.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if args.ids:
        rows = [r for r in rows if r['id'] in args.ids.split(',')]
    checks = json.loads(args.checks.read_text())
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root/'backend').rglob('*.py'))
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    config = ModelConfig.from_env()
    if args.thinking is not None:
        config = replace(config,enable_thinking=args.thinking == 'true')
    if args.max_tokens is not None:
        config = replace(config,max_tokens=args.max_tokens)
    agent_config = AgentConfig.from_env()
    if args.top_k is not None:
        agent_config = replace(agent_config, retrieval_top_k=args.top_k)
    if args.citation_anchors is not None:
        agent_config = replace(agent_config, citation_anchors=args.citation_anchors)
    report = {'description': 'Live RAG; local regex content checks, not official LLM judging.',
              'model': config.model, 'source_hashes': manifest, 'results': [],
              'agent_config': asdict(agent_config),
              'generation_config': {k: getattr(config,k) for k in ('temperature','max_tokens','response_format','enable_thinking','min_request_interval')},
              'question_file_hash': hashlib.sha256(args.questions.read_bytes()).hexdigest(),
              'check_file_hash': hashlib.sha256(args.checks.read_bytes()).hexdigest(),
              'unprocessed_ids': [r['id'] for r in rows]}
    save_report(report, args.output)
    start = time.monotonic()
    # A benchmark must not silently start with unavailable remote retrieval models.
    health = ProxyClient(ProxyConfig.from_env())
    try:
        vectors = health.embed(['Проверка доступности поиска'], time.monotonic()+30)
        order = health.rerank('срок оплаты', ['Оплата в течение 30 дней.'], 1, time.monotonic()+30)
        report['retrieval_health'] = {'embedding_dimension': len(vectors[0]), 'reranker_ok': order == [0]}
    finally:
        health.close()
    retriever = create_retriever(data_dir=Path('materials'), deadline=start+1050)
    if retriever.index.embeddings is None:
        raise RuntimeError('Benchmark requires a dense index; refusing silent BM25 fallback')
    rag_models = TracedRagModels(retriever.retriever.models)
    retriever.retriever.models = rag_models
    measured_rag = TracedRetriever(retriever)
    model = CountingModel(ProxyLLM(config))
    agent = LegalAgent(measured_rag, model, config=agent_config)
    try:
        for row in rows:
            model.trace.clear(); model.stages.clear(); model.errors.clear(); measured_rag.trace.clear()
            rag_models.trace.clear()
            began = time.monotonic()
            result = agent.answer(row['question'], deadline=began+args.question_timeout)
            record = {'id': row['id'], 'question': row['question'], 'result': result.to_dict(),
                      'elapsed_seconds': time.monotonic()-began,
                      'model_trace': list(model.trace), 'retrieval_trace': list(measured_rag.trace),
                      'rag_model_trace': list(rag_models.trace),
                      'check': content_check(result, checks[row['id']])}
            report['results'].append(record)
            report['unprocessed_ids'].remove(row['id'])
            report['elapsed_seconds'] = time.monotonic()-start
            report['summary'] = {
                'processed': len(report['results']),
                'content_pass': sum(r['check']['pass'] for r in report['results']),
                'unnecessary_clarifications': sum(r['check']['unnecessary_clarification'] for r in report['results']),
                'technical_failures': sum(r['result']['verification'] in ('technical_error','time_limit','context_limit') for r in report['results'])}
            report['summary']['degraded_retrieval_rows'] = sum(any(not e['ok'] for e in r['rag_model_trace']) for r in report['results'])
            save_report(report, args.output)
            refresh(root)
            print(json.dumps({'id': row['id'], 'status': result.status, 'seconds': round(record['elapsed_seconds'],2), **record['check']},ensure_ascii=False),flush=True)
    finally:
        close_retriever(retriever)


if __name__ == '__main__':
    main()

"""CSV adapter; platform layout requires a separate export build.

Production retrieval is loaded once through RETRIEVER_FACTORY before processing.
"""
import argparse
import csv
import os
import math
import json
import sys
import time
from pathlib import Path
from agent.factory import create_agent, create_server_agent, retriever_factory
from agent.llm_client import ModelConfig, ProxyLLM
from agent.checkpoints import atomic_replace


def build_agent(allow_mock=False, *, data_dir=None, deadline=None):
    if allow_mock:
        return create_agent(allow_mock=True)
    return create_server_agent(data_dir or os.getenv('DATA_DIR', 'data'), deadline)


def preflight(data_dir, input_path):
    """Validate wiring without constructing an index or sending model requests."""
    ProxyLLM(ModelConfig.from_env())
    top_k = int(os.getenv('TOP_K', '8'))
    if not 1 <= top_k <= 30:
        raise ValueError('TOP_K must be between 1 and 30')
    if not Path(input_path).is_file():
        raise FileNotFoundError('Question file missing')
    root = Path(data_dir)
    if not any((root / name).is_file() for name in
               ('knowledge-base.zip', 'kb.zip', 'knowledge_base.zip')) and not (root / 'knowledge-base').is_dir():
        raise FileNotFoundError('Knowledge base missing')
    retriever_factory()
    return {'configuration': 'ok', 'retriever_factory': 'importable',
            'model_called': False, 'index_initialized': False}


TECHNICAL_FALLBACK = 'Не удалось обработать вопрос из-за технической ошибки.'
TIME_FALLBACK = 'Не удалось завершить проверку ответа в отведённое время.'


def save_answers(rows, answers, output_path):
    """Atomic checkpoint always contains every ID, including unprocessed placeholders."""
    if len(rows) != len(answers):
        raise ValueError('Each input row must have an answer')
    output_path = Path(output_path)
    temporary = output_path.with_suffix(output_path.suffix + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['id', 'answer'])
            writer.writeheader()
            for row, answer in zip(rows, answers):
                writer.writerow({'id': row['id'], 'answer': answer})
        atomic_replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_csv(agent, input_path, output_path, *, time_budget_seconds=1050,
            checkpoint_every=1, deadline=None, question_timeout_seconds=90):
    if (not math.isfinite(question_timeout_seconds) or question_timeout_seconds <= 0
            or not math.isfinite(time_budget_seconds) or time_budget_seconds < 0
            or not isinstance(checkpoint_every, int) or isinstance(checkpoint_every, bool)
            or checkpoint_every < 1 or (deadline is not None and not math.isfinite(deadline))):
        raise ValueError('Invalid CSV processing limits')
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError('Input and output paths must be different')
    started = time.monotonic()
    deadline = min(deadline, started + time_budget_seconds) if deadline is not None else started + time_budget_seconds
    with open(input_path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'question']:
            raise ValueError('Expected CSV columns id,question')
        rows = list(reader)
    ids = [row['id'] for row in rows]
    if any(not i or not i.strip() for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('IDs must be nonempty and unique')
    if any(not isinstance(row.get('question'), str) or not row['question'].strip() or None in row for row in rows):
        raise ValueError('Invalid question row')
    answers = [TIME_FALLBACK] * len(rows)
    save_answers(rows, answers, output_path)
    attempted = errors = 0
    for i, row in enumerate(rows):
        if time.monotonic() >= deadline:
            break
        attempted += 1
        try:
            # The deadline hook is optional for adapters implementing only answer().
            bounded = getattr(agent, 'answer_with_deadline', None)
            row_deadline = min(deadline, time.monotonic() + question_timeout_seconds)
            result = (bounded(row['question'], history=[], deadline=row_deadline) if callable(bounded)
                      else agent.answer(row['question'], history=[]))
            if not isinstance(result.answer, str) or not result.answer.strip() or len(result.answer) > 10000:
                raise ValueError('Invalid answer length')
            answers[i] = result.answer
            if result.verification in ('technical_error', 'context_limit', 'time_limit'):
                errors += 1
            print(json.dumps({'row': i + 1, 'status': result.status,
                              'verification': result.verification,
                              'search_count': result.search_count}), file=sys.stderr)
        except Exception as exc:
            # Logs contain row position and exception class only.
            print(f'Question {i + 1}: {type(exc).__name__}', file=sys.stderr)
            answers[i] = TECHNICAL_FALLBACK
            errors += 1
        if attempted % checkpoint_every == 0:
            save_answers(rows, answers, output_path)
    save_answers(rows, answers, output_path)
    return {'rows': len(rows), 'attempted': attempted, 'technical_errors': errors,
            'unprocessed': len(rows) - attempted, 'elapsed_seconds': time.monotonic() - started}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Validate configuration without API calls or indexing')
    parser.add_argument('--mock', action='store_true', help='LOCAL TEST ONLY: synthetic RAG data')
    parser.add_argument('--input', default=str(Path(os.getenv('DATA_DIR', 'data')) / 'questions.csv'))
    parser.add_argument('--question-timeout', type=float, default=os.getenv('QUESTION_TIMEOUT_SECONDS', '90'))
    parser.add_argument('--output', default='submission.csv')
    parser.add_argument('--time-budget', type=float, default=float(os.getenv('CSV_TIME_BUDGET', '1050')))
    args = parser.parse_args()
    if not math.isfinite(args.time_budget) or not 0 <= args.time_budget <= 1140:
        parser.error('--time-budget must be between 0 and 1140 seconds')
    if args.mock and Path(args.output).name.casefold() == 'submission.csv':
        parser.error('For mock runs use --output mock_output.csv to avoid accidental submission')
    if not math.isfinite(args.question_timeout) or args.question_timeout <= 0:
        parser.error('--question-timeout must be finite and positive')
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error('Input and output paths must be different')
    try:
        data_dir = Path(os.getenv('DATA_DIR', 'data'))
        if args.check:
            if args.mock:
                parser.error('--check requires production configuration')
            print(json.dumps(preflight(data_dir, args.input)))
            return
        deadline = started + args.time_budget
        agent = build_agent(args.mock, data_dir=data_dir, deadline=deadline)
        stats = run_csv(agent, args.input, args.output, time_budget_seconds=args.time_budget,
                        deadline=deadline, question_timeout_seconds=args.question_timeout)
        print(json.dumps(stats))
    except Exception as exc:
        # Exception messages and tracebacks may contain credentials or request data.
        print('Startup or CSV failure: ' + type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()

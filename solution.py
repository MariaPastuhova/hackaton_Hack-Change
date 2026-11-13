"""CSV adapter. Root-level modules are compatible with the submission layout.

Real RAG must be connected in build_agent before an actual submission.
"""
import argparse
import csv
import os
import math
import sys
import time
from pathlib import Path
from agent_factory import create_agent
from agent_io import atomic_replace


def build_agent(allow_mock=False):
    # Production integration initializes the retriever from the supplied knowledge base.
    return create_agent(allow_mock=allow_mock)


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
            checkpoint_every=1, deadline=None):
    if (not math.isfinite(time_budget_seconds) or time_budget_seconds < 0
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
            result = (bounded(row['question'], history=[], deadline=deadline) if callable(bounded)
                      else agent.answer(row['question'], history=[]))
            if not isinstance(result.answer, str) or not result.answer.strip() or len(result.answer) > 10000:
                raise ValueError('Invalid answer length')
            answers[i] = result.answer
            if result.verification in ('technical_error', 'context_limit', 'time_limit'):
                errors += 1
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
    parser.add_argument('--mock', action='store_true', help='LOCAL TEST ONLY: synthetic RAG data')
    parser.add_argument('--input', default=str(Path(os.getenv('DATA_DIR', 'data')) / 'questions.csv'))
    parser.add_argument('--output', default='submission.csv')
    parser.add_argument('--time-budget', type=float, default=float(os.getenv('CSV_TIME_BUDGET', '1050')))
    args = parser.parse_args()
    if not math.isfinite(args.time_budget) or args.time_budget < 0:
        parser.error('--time-budget must be finite and nonnegative')
    if args.mock and Path(args.output).name.casefold() == 'submission.csv':
        parser.error('For mock runs use --output mock_output.csv to avoid accidental submission')
    agent = build_agent(args.mock)
    run_csv(agent, args.input, args.output, time_budget_seconds=args.time_budget,
            deadline=started + args.time_budget)


if __name__ == '__main__':
    main()

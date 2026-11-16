"""Measure retrieval coverage against independently selected source clauses.

This checks presence of supporting text, not whether the generated conclusion is valid.
"""
import json
from pathlib import Path
import re

from scripts.evaluate_agent import load_cases
from agent.citations import resolve_citations
from agent.service import validate_candidate
from legal_types import Fragment, DateCondition


def coverage(report, materials=Path('materials')):
    cases = {c['demo_id']: c for c in load_cases(materials, Path('tests/fixtures/evaluation/cases.json')) if 'demo_id' in c}
    normalize = lambda text: re.sub(r'\s+', ' ', text).strip()
    rows, validation = [], []
    for row in report['results']:
        for stage in row.get('model_trace', []):
            if stage['stage'] not in ('draft','repair') or 'output' not in stage:
                continue
            candidate = resolve_citations(stage['output'],stage['input'].get('citation_options', []))
            fragments = []
            for source in stage['input']['documents']:
                source = dict(source)
                source['date_conditions'] = tuple(DateCondition(**c) for c in source.get('date_conditions', []))
                fragments.append(Fragment(**source))
            errors = validate_candidate(candidate,fragments)
            if errors:
                validation.append({'id':row['id'],'stage':stage['stage'],'errors':errors})
        if row['id'] not in cases:
            continue
        expected = cases[row['id']]['fragments']
        found = [f for t in row['retrieval_trace'] for f in t.get('fragments', [])]
        present = {f.chunk_id: any(normalize(f.text) in normalize(r['text']) for r in found) for f in expected}
        rows.append({'id': row['id'], 'expected_clauses': present,
                     'all_present': all(present.values()) if present else None})
    return {'note': 'Exact supporting-text presence; not semantic answer correctness.',
            'all_present': sum(r['all_present'] is True for r in rows),
            'with_reference': sum(r['all_present'] is not None for r in rows), 'rows': rows,
            'candidate_validation_failures': validation,
            'invalid_quote_events': sum(any(e.startswith('Quote is not') for e in item['errors']) for item in validation)}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    result = coverage(json.loads(args.report.read_text()))
    target = args.report.with_suffix('.coverage.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))

"""Reapply one frozen set of local content checks to completed runs only."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.quality_eval import content_check
from scripts.evaluate_agent import save_report
from scripts.quality_report import refresh


def rescore(path, checks_path):
    report = json.loads(path.read_text())
    if report.get('unprocessed_ids'):
        raise ValueError('Do not rewrite an active/incomplete evaluation')
    checks = json.loads(checks_path.read_text())
    for row in report['results']:
        row['check'] = content_check(SimpleNamespace(**row['result']),checks[row['id']])
    report['original_check_file_hash'] = report.get('original_check_file_hash', report['check_file_hash'])
    report['check_file_hash'] = hashlib.sha256(checks_path.read_bytes()).hexdigest()
    report['summary']['content_pass'] = sum(r['check']['pass'] for r in report['results'])
    report['summary']['unnecessary_clarifications'] = sum(r['check']['unnecessary_clarification'] for r in report['results'])
    save_report(report,path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--checks',type=Path,default=Path('tests/fixtures/evaluation/public_checks.json'))
    args = parser.parse_args()
    for path in args.reports:
        rescore(path,args.checks)
    refresh()

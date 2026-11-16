"""Refresh the measured portion of the improvement journal after each checkpoint."""
import json
from pathlib import Path


def refresh(root=Path('.')):
    directory = root/'local/quality'
    lines = ['<!-- quality-results:start -->', '## Измеренные результаты', '',
             'Локальная проверка ключевых фактов; не официальный Score. Незавершённые запуски помечены.', '',
             '| Запуск | Обработано | Проверка содержания | Из них без лишних уточнений | Лишние уточнения всего | Тех. сбои | Деградация поиска | Время, с |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for path in sorted(directory.glob('*.json')):
        if 'aborted' in path.name:
            continue
        report = json.loads(path.read_text())
        s = report.get('summary')
        if not s:
            continue
        label = path.stem + (' (не завершён)' if report.get('unprocessed_ids') else '')
        clean = sum(r['check']['pass'] and not r['check']['unnecessary_clarification'] for r in report['results'])
        lines.append(f'| [{label}](local/quality/{path.name}) | {s["processed"]} | {s["content_pass"]} | {clean} | {s["unnecessary_clarifications"]} | {s["technical_failures"]} | {s.get("degraded_retrieval_rows", "—")} | {report["elapsed_seconds"]:.1f} |')
        answers = ['# '+path.stem, '', report['description'], '']
        for r in report['results']:
            answers.extend(['## '+r['id'], '', r['question'], '', r['result']['answer'], '',
                            'Локальная проверка: '+json.dumps(r['check'], ensure_ascii=False), ''])
        path.with_suffix('.md').write_text('\n'.join(answers)+'\n')
    lines.extend(['', '<!-- quality-results:end -->'])
    journal = root/'QUALITY_IMPROVEMENTS.md'
    text = journal.read_text()
    start, end = '<!-- quality-results:start -->', '<!-- quality-results:end -->'
    if start in text:
        text = text[:text.index(start)]+'\n'.join(lines)+text[text.index(end)+len(end):]
    else:
        text += '\n'+'\n'.join(lines)+'\n'
    journal.write_text(text)


if __name__ == '__main__':
    refresh()

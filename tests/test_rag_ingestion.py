import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from rag.ingestion import load_documents, link_documents, parse_structure, split_into_chunks, tokenize
from rag_support import BASE, AMENDMENT, OLD, NEW, LETTER, config, corpus


class RagIngestionTests(unittest.TestCase):
    def test_decoding_docx_diagnostics_and_exact_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = '\ufeffНазвание\r\n1. Раздел\r\n1.1. Точный текст ё — 13.11.\r\n'
            docx = io.BytesIO()
            with ZipFile(docx, 'w') as z:
                z.writestr('word/document.xml', '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Первый</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Таблица</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
            path = root / 'kb.zip'
            with ZipFile(path, 'w') as z:
                z.writestr('source.txt', raw.encode())
                z.writestr('source.docx', docx.getvalue())
                z.writestr('broken.md', b'\xff')
                z.writestr('source.pdf', b'pdf')
                z.writestr('__MACOSX/._source.txt', b'ignored')
            with self.assertLogs('rag.ingestion', level='WARNING') as logs:
                docs = load_documents(path)
            self.assertEqual(len(docs), 2)
            self.assertEqual(len(logs.output), 2)
            source = next(d for d in docs if d.source_filename == 'source.txt')
            self.assertEqual(source.raw_text, raw.removeprefix('\ufeff'))
            self.assertEqual(next(d for d in docs if d.source_filename.endswith('.docx')).raw_text, 'Первый\nТаблица')
            chunks = split_into_chunks(source, parse_structure(source), config(root))
            self.assertTrue(all(source.raw_text[c.start_char:c.end_char] in c.embedding_text for c in chunks))

    def test_long_document_covers_tail_and_identifiers_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = 'Статья 284. Ставки\n1. ' + ('Очень длинный абзац с условиями. ' * 4000) + '\n13.11. Уникальныйхвост\n'
            corpus(tmp, {'law.txt': raw})
            doc, = load_documents(Path(tmp) / 'knowledge-base')
            for chunker in ('structural', 'fixed', 'common'):
                cfg = config(tmp, chunker=chunker)
                chunks = split_into_chunks(doc, parse_structure(doc), cfg)
                self.assertTrue(any('Уникальныйхвост' in c.embedding_text for c in chunks))
                coverage = bytearray(len(raw))
                for chunk in chunks:
                    self.assertLessEqual(chunk.end_char - chunk.start_char, cfg.chunk_max_chars)
                    self.assertLessEqual(len(chunk.embedding_text), cfg.chunk_max_chars)
                    coverage[chunk.start_char:chunk.end_char] = b'\1' * (chunk.end_char - chunk.start_char)
                self.assertTrue(all(coverage))
            tokens = tokenize('Ёж П–17/2024 ст. 13.11 НК 1 2')
            self.assertIn('еж', tokens)
            self.assertIn('п-17/2024', tokens)
            self.assertIn('13.11', tokens)
            self.assertIn('1', tokens)

    def test_grounded_dates_relations_and_distinct_entities(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'base.txt': BASE, 'amend.txt': AMENDMENT, 'old.txt': OLD, 'new.txt': NEW,
                         'letter.txt': LETTER, 'other.txt': BASE.replace('П-17/2024', 'ПТ-05/2023').replace('Альфа-Трейд', 'Альфа-Трейдинг')})
            docs, relations = link_documents(load_documents(Path(tmp) / 'knowledge-base'))
            byname = {d.source_filename: d for d in docs}
            amendment = byname['amend.txt']
            self.assertEqual(amendment.amends_document_id, byname['base.txt'].document_id)
            self.assertEqual(amendment.signed_date, '2024-09-03')
            self.assertEqual(amendment.valid_from, '2024-09-03')
            self.assertEqual(amendment.date_conditions[0].event_kind, 'specification_signed')
            self.assertEqual(amendment.date_conditions[0].operator, 'gt')
            self.assertEqual(amendment.date_conditions[0].value, '2024-10-01')
            self.assertEqual(byname['old.txt'].valid_to, '2025-02-28')
            self.assertIsNone(byname['old.txt'].valid_from)
            self.assertEqual(byname['new.txt'].valid_from, '2025-03-01')
            self.assertEqual(byname['base.txt'].date_conditions, ())
            self.assertNotEqual(byname['base.txt'].counterparty, byname['other.txt'].counterparty)
            self.assertEqual({r.kind for r in relations}, {'amends', 'supersedes', 'supplements'})
            self.assertEqual(byname['letter.txt'].date_conditions[0].event_kind, 'legal_as_of')
            self.assertEqual(byname['letter.txt'].date_conditions[0].operator, 'ge')
            self.assertEqual(byname['letter.txt'].date_conditions[0].value, '2025-04-21')

    def test_empty_or_unreadable_corpus_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'bad.txt').write_bytes(b'\xff')
            with self.assertLogs('rag.ingestion'), self.assertRaises(RuntimeError):
                load_documents(tmp)

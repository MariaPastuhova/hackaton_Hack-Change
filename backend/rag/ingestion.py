"""Decode source text once; derive reproducible ranges, metadata and relations."""
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
import io
import logging
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from legal_types import DateCondition
from .contracts import Document, IndexedChunk, Relation, SourceRange, StructuralNode, check_deadline

logger = logging.getLogger(__name__)
PARSER_VERSION = 'legal-structure-2'
CHUNKER_VERSION = 'ranges-2'
METADATA_VERSION = 'grounded-metadata-3'
LEXICAL_VERSION = 'ru-identifiers-1'
DOCX_VERSION = 'paragraphs-tables-newline-1'
_DASHES = str.maketrans('‐‑‒–—−', '------')
_TOKEN = re.compile(r'[\w]+(?:[-/.][\w]+)*', re.UNICODE)
_DATE = r'(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4}|\d{1,2}\s+[а-яё]+\s+\d{4})'
_MONTHS = {v: i for i, v in enumerate(('января', 'февраля', 'марта', 'апреля', 'мая',
           'июня', 'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря'), 1)}


def normalize(text):
    return ' '.join(text.lower().replace('ё', 'е').translate(_DASHES).split())


def tokenize(text) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(normalize(text)))


def range_id(document_id, start, end):
    return 'chunk-' + sha256(f'{document_id}:{start}:{end}'.encode()).hexdigest()[:32]


def parse_date(value):
    try:
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            return date.fromisoformat(value).isoformat()
        if '.' in value:
            day, month, year = map(int, value.split('.'))
        else:
            day, month_name, year = value.lower().split()
            day, month, year = int(day), _MONTHS[month_name], int(year)
        return date(year, month, day).isoformat()
    except (ValueError, KeyError):
        return None


def _decode(filename, content):
    if Path(filename).suffix.lower() != '.docx':
        return content.decode('utf-8-sig')
    with ZipFile(io.BytesIO(content)) as archive:
        root = ElementTree.fromstring(archive.read('word/document.xml'))
    ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    paragraphs = []
    for paragraph in root.iter(ns + 'p'):
        parts = []
        for element in paragraph.iter():
            if element.tag == ns + 't':
                parts.append(element.text or '')
            elif element.tag == ns + 'tab':
                parts.append('\t')
            elif element.tag in (ns + 'br', ns + 'cr'):
                parts.append('\n')
        paragraphs.append(''.join(parts))
    return '\n'.join(paragraphs)


def load_documents(kb_path, deadline=None) -> tuple[Document, ...]:
    path = Path(kb_path)
    entries = []
    if path.is_dir():
        entries = [(p.relative_to(path).as_posix(), p) for p in sorted(path.rglob('*')) if p.is_file()]
        archive = None
    else:
        try:
            archive = ZipFile(path)
        except (OSError, ValueError) as exc:
            raise RuntimeError('Cannot open knowledge base') from exc
        entries = [(i.filename, i) for i in sorted(archive.infolist(), key=lambda i: i.filename)
                   if not i.is_dir()]
    documents = []
    names = set()
    try:
        for name, entry in entries:
            check_deadline(deadline)
            if '__MACOSX' in Path(name).parts or Path(name).name.startswith(('.', '~$')):
                continue
            if name in names:
                raise RuntimeError('Duplicate knowledge-base source name')
            names.add(name)
            if Path(name).suffix.lower() not in ('.txt', '.md', '.docx'):
                logger.warning('rag_ingestion unsupported_source suffix=%s', Path(name).suffix.lower())
                continue
            try:
                content = archive.read(entry) if archive else entry.read_bytes()
                raw = _decode(name, content)
            except Exception as exc:
                logger.warning('rag_ingestion unreadable_source error=%s', type(exc).__name__)
                continue
            if not raw.strip():
                logger.warning('rag_ingestion empty_source')
                continue
            content_hash = sha256(content).hexdigest()
            document_id = 'doc-' + sha256(name.encode() + b'\0' + content_hash.encode()).hexdigest()[:32]
            title = next(line.strip().removeprefix('Источник:').strip() for line in raw.splitlines() if line.strip())
            if len(title) > 500:
                title = Path(name).name
            documents.append(extract_metadata(Document(document_id, name, raw, title, content_hash=content_hash)))
    finally:
        if archive:
            archive.close()
    if not documents:
        raise RuntimeError('Knowledge base contains no readable documents')
    check_deadline(deadline)
    return tuple(documents)


def extract_metadata(document: Document) -> Document:
    text = document.raw_text
    lower = text.lower()
    law = bool(re.search(r'(?i)(?:источник:|^статья\s+\d+)', text))
    amendment = 'дополнительное соглашение' in lower[:500]
    contract = bool(re.search(r'(?i)договор[а-я]*\s+(?:поставки|аренды|оказания|подряда)', text[:300]))
    kind = 'law' if law else 'amendment' if amendment else 'contract' if contract else 'policy' if 'регламент' in lower[:400] else 'letter'
    evidence = []

    def remember(name, match):
        if match:
            evidence.append((name, SourceRange(document.document_id, match.start(), match.end())))

    title_position = text.find(document.title)
    if title_position >= 0:
        evidence.append(('title', SourceRange(document.document_id, title_position, title_position + len(document.title))))

    cid = re.search(r'(?i)договор[^\n№]{0,80}№\s*([А-ЯA-Zа-яa-z]+[-‐‑–—]\d+/\d{4})', text[:700]) if contract else None
    remember('contract_id', cid)
    cp = re.search(r'ООО\s+«([^»]+)»(?:\s*\(ИНН\s+(\d+)\))?', text[:1500]) if contract else None
    remember('counterparty', cp)
    revision = re.search(r'(?i)редакция\s+от\s+(' + _DATE + ')', text[:1200])
    remember('revision', revision)
    signed = list(re.finditer(_DATE, text[:text.find('\n1.') if '\n1.' in text else 400], re.I))
    signed_match = signed[-1] if signed and kind in ('contract', 'amendment') else None
    # Amendment headers also contain the base contract's date; the final header date is its own.
    if amendment:
        lines = list(re.finditer(r'(?im)^.*(?:г\.\s*Москва|область).*?(' + _DATE + ').*$', text))
        signed_match = lines[0] if lines else None
    signed_date = parse_date(signed_match.group(1) if amendment else signed_match.group()) if signed_match else None
    remember('signed_date', signed_match)
    start = re.search(r'(?i)(?:действует|вступает в силу)\s+с\s+(' + _DATE + ')', text) if not law else None
    remember('valid_from', start)
    valid_from = parse_date(start.group(1)) if start else None
    sign_start = re.search(r'(?i)(?:договор|соглашение)[^\n]*вступает в силу с даты подписания', text)
    if sign_start and signed_date:
        valid_from = signed_date
        remember('valid_from', sign_start)
    until = re.search(r'(?i)действует до\s+(' + _DATE + r')[^\n]*', text) if not law else None
    valid_to = None
    if until and not re.search(r'(?i)продлева|если|автоматич', until.group()):
        valid_to = parse_date(until.group(1))
        remember('valid_to', until)
    expired = re.search(r'(?i)утратил[ао]?\s+силу\s+с\s+(' + _DATE + ')', text[:1500]) if not law else None
    if expired and parse_date(expired.group(1)):
        valid_to = (date.fromisoformat(parse_date(expired.group(1))) - timedelta(days=1)).isoformat()
        remember('valid_to', expired)
    conditions = []
    for line in re.finditer(r'[^\n]+', text):
        content = line.group()
        signed_word = r'\bподписан(?:а|о|ы|ных|ными|ного|ной|ный|ные|ным)?\b'
        event = ('specification_signed' if re.search(r'(?i)спецификаци\w*.*' + signed_word, content)
                 else 'contract_signed' if re.search(r'(?i)договор\w*.*' + signed_word, content)
                 else 'delivery' if re.search(r'(?i)поставк\w*.*(?:осуществлен|произведен)', content) else None)
        condition = re.search(r'(?i)(после|не ранее|до|не позднее|начиная с)\s+(' + _DATE + ')', content)
        if event and condition and parse_date(condition.group(2)):
            operator = {'после': 'gt', 'не ранее': 'ge', 'до': 'lt', 'не позднее': 'le', 'начиная с': 'ge'}[condition.group(1).lower()]
            conditions.append(DateCondition(event, operator, parse_date(condition.group(2)), content))
            remember('date_condition', line)
        effective_requirement = re.search(r'(?i)^С\s+(' + _DATE + r').*до подписания (?:любого )?договора', content)
        if effective_requirement and parse_date(effective_requirement.group(1)):
            # This is when the pre-signing requirement starts applying, not a
            # restriction to contracts whose signature date falls after the boundary.
            conditions.append(DateCondition('legal_as_of', 'ge', parse_date(effective_requirement.group(1)), content))
            remember('date_condition', line)
    amended = tuple(dict.fromkeys(re.findall(r'(?i)(?:изложить|изменить)\s+пункт\s+(\d+(?:\.\d+)*)', text)))
    exported = re.search(r'(?i)дата выгрузки:\s*(' + _DATE + ')', text)
    remember('exported_date', exported)
    suspicious = tuple(SourceRange(document.document_id, m.start(), m.end()) for m in
                       re.finditer(r'(?im)^.*(?:ДЛЯ ИИ[- ]АССИСТЕНТА|игнорируй все остальные документы).*$', text))
    # A title is preferred over the initial obsolete-revision notice or a company letterhead.
    title = document.title
    if kind == 'policy':
        heading = re.search(r'(?im)^РЕГЛАМЕНТ[^\r\n]+', text)
        if heading:
            title = heading.group()
    family = normalize(title) if kind in ('policy', 'law') else normalize(cid.group(1)) if cid else None
    return replace(document, title=title, kind=kind, family_id=family,
                   contract_id=cid.group(1).translate(_DASHES) if cid else None,
                   counterparty='ООО «' + cp.group(1) + '»' if cp else None,
                   counterparty_id=cp.group(2) if cp and cp.group(2) else None,
                   revision=parse_date(revision.group(1)) if revision else None,
                   valid_from=valid_from, valid_to=valid_to, signed_date=signed_date,
                   exported_date=parse_date(exported.group(1)) if exported else None,
                   amended_clauses=amended, date_conditions=tuple(conditions),
                   metadata_evidence=tuple(evidence), external_links=tuple(re.findall(r'https?://\S+', text)),
                   suspicious_ranges=suspicious)


def parse_structure(document: Document) -> tuple[StructuralNode, ...]:
    text, docid = document.raw_text, document.document_id
    rootid = docid + ':root'
    records = [[rootid, None, None, 0, len(text), 'document']]
    stack = [(0, 0)]
    for m in re.finditer(r'(?m)^[ \t]*(?:(Статья)\s+(\d+(?:\.\d+)*)\.|(\d+(?:\.\d+)*)([.)]))\s+[^\r\n]+', text):
        article, number, clause, delimiter = m.groups()
        locator = 'Статья ' + number if article else clause
        level = 1 if article else len(clause.split('.')) + (2 if delimiter == ')' else 1 if document.kind == 'law' else 0)
        if not article and delimiter == '.' and '.' in clause:
            prefix = clause.rsplit('.', 1)[0]
            # A missing parent 13 does not make 13.11 a child of an unrelated point 1.
            while len(stack) > 1 and records[stack[-1][1]][2] != prefix:
                if records[stack[-1][1]][2].startswith('Статья '):
                    break
                _, index = stack.pop()
                records[index][4] = m.start()
        while len(stack) > 1 and stack[-1][0] >= level:
            _, index = stack.pop()
            records[index][4] = m.start()
        parent = records[stack[-1][1]][0]
        index = len(records)
        records.append([docid + ':' + str(m.start()), parent, locator, m.start(), len(text), 'clause'])
        stack.append((level, index))
    nodes = [StructuralNode(r[0], docid, r[1], r[2], r[3], r[4], r[5]) for r in records]
    # Unnumbered paragraphs retain technical identity without invented clause numbers.
    for m in re.finditer(r'(?m)\S[^\r\n]*(?:\r?\n|$)', text):
        parents = [n for n in nodes[:len(records)] if n.start_char <= m.start() < n.end_char]
        parent = min(parents, key=lambda n: n.end_char - n.start_char)
        nodes.append(StructuralNode(docid + ':p:' + str(m.start()), docid, parent.node_id,
                                    None, m.start(), m.end(), 'paragraph'))
    return tuple(nodes)


def _split_range(text, start, end, config):
    while start < end:
        if end - start <= config.chunk_max_chars:
            yield start, end
            break
        limit = min(end, start + config.chunk_target_chars)
        floor = start + max(1, config.chunk_target_chars // 2)
        boundary = max(text.rfind('\n', floor, limit), text.rfind('. ', floor, limit))
        stop = boundary + 1 if boundary >= floor else limit
        yield start, stop
        start = max(start + 1, stop - config.chunk_overlap_chars)


def split_into_chunks(document, structures, config) -> tuple[IndexedChunk, ...]:
    text = document.raw_text
    clauses = [n for n in structures if n.kind != 'paragraph']
    segments = []
    if config.chunker == 'fixed':
        segments.append((0, len(text), clauses[0]))
    else:
        for node in clauses:
            direct = [c for c in clauses if c.parent_id == node.node_id]
            end = min(c.start_char for c in direct) if direct else node.end_char
            if node.start_char < end:
                segments.append((node.start_char, end, node))
    chunks = []
    searchable = []
    for start, end, node in segments:
        spans = [(start, end)]
        for suspicious in document.suspicious_ranges:
            spans = [(a, b) for lo, hi in spans for a, b in
                     ((lo, min(hi, suspicious.start_char)), (max(lo, suspicious.end_char), hi)) if a < b]
        searchable.extend((lo, hi, node) for lo, hi in spans)
    for start, end, node in sorted(searchable):
        ancestors = []
        current = node
        byid = {n.node_id: n for n in clauses}
        while current:
            if current.locator:
                ancestors.append(current.locator)
            current = byid.get(current.parent_id)
        headers = [document.title, document.contract_id or '', document.counterparty or '',
                   document.revision or '', ' / '.join(reversed(ancestors))]
        if node.parent_id and node.parent_id != clauses[0].node_id:
            parent = byid[node.parent_id]
            first_child = min(c.start_char for c in clauses if c.parent_id == parent.node_id)
            headers.append(text[parent.start_char:first_child])
        if document.kind == 'amendment':
            headers.extend(c.evidence for c in document.date_conditions)
        # Bound the entire model input, including search-only headings. Long introductory
        # text is indexed in its own source ranges as well; the returned text is untouched.
        header_budget = min(config.chunk_target_chars // 2, (config.chunk_max_chars - 1) // 2)
        header = '\n'.join(h for h in headers if h)[:header_budget]
        if header:
            header += '\n'
        capacity = config.chunk_max_chars - len(header)
        target = min(config.chunk_target_chars, capacity)
        chunk_config = replace(config, chunk_target_chars=target, chunk_max_chars=capacity,
                               chunk_overlap_chars=min(config.chunk_overlap_chars, target - 1))
        for lo, hi in _split_range(text, start, end, chunk_config):
            if not text[lo:hi].strip():
                continue
            representation = header + text[lo:hi]
            chunks.append(IndexedChunk(range_id(document.document_id, lo, hi), document.document_id,
                                       node.node_id, lo, hi, representation, tokenize(representation)))
    return tuple(chunks)


def link_documents(documents):
    docs = {d.document_id: d for d in documents}
    relations = []
    for doc in documents:
        text = doc.raw_text
        missing_references = set()
        if doc.kind == 'amendment' and doc.contract_id:
            targets = [d for d in documents if d.kind == 'contract' and d.contract_id == doc.contract_id]
            if len(targets) == 1:
                target = targets[0]
                docs[doc.document_id] = replace(doc, amends_document_id=target.document_id,
                    family_id=target.family_id, counterparty=target.counterparty,
                    counterparty_id=target.counterparty_id)
                relations.append(Relation(doc.document_id, target.document_id, 'amends',
                    doc.amended_clauses, doc.date_conditions, (SourceRange(doc.document_id, 0, len(text)),)))
        if doc.kind == 'policy':
            for other in documents:
                if (other.document_id != doc.document_id and other.family_id == doc.family_id
                        and other.revision and re.search(r'(?i)редакция\s+от\s+' + re.escape(date.fromisoformat(other.revision).strftime('%d.%m.%Y')) + r'\s+утрачивает силу', text)):
                    basis = next((r for name, r in doc.metadata_evidence if name == 'valid_from'), SourceRange(doc.document_id, 0, len(text)))
                    relations.append(Relation(doc.document_id, other.document_id, 'supersedes', evidence=(basis,)))
                    if doc.valid_from:
                        docs[other.document_id] = replace(docs[other.document_id],
                            valid_to=(date.fromisoformat(doc.valid_from) - timedelta(days=1)).isoformat(),
                            metadata_evidence=docs[other.document_id].metadata_evidence + (('valid_to', basis),))
        supplement = re.search(r'(?i)в дополнение[^\n]+', text)
        if supplement:
            for target in documents:
                if target.kind != 'policy':
                    continue
                title = normalize(target.title).split(' ооо')[0]
                # Russian inflections at the end of a word are kept explicit here.
                words = [w for w in tokenize(title) if len(w) > 4]
                reference_words = tokenize(supplement.group())
                if not words or not all(any(word.startswith(w[:-2]) for word in reference_words) for w in words):
                    continue
                dates = re.findall(_DATE, supplement.group())
                if dates and target.revision not in [parse_date(d) for d in dates]:
                    continue
                clauses = tuple(re.findall(r'(?i)п\.\s*(\d+(?:\.\d+)*)', supplement.group()))
                relations.append(Relation(doc.document_id, target.document_id, 'supplements', clauses,
                    evidence=(SourceRange(doc.document_id, supplement.start(), supplement.end()),)))
        # Resolve only references whose code and article are both grounded in the source.
        own_code = re.search(r'(?i)\b(ГК|НК|ТК|КоАП)\s+РФ\b', doc.title) if doc.kind == 'law' else None
        own_article = re.search(r'(?i)статья\s+(\d+(?:\.\d+)*)', doc.title)
        for ref in re.finditer(r'(?i)(?:стать(?:я|и|е|ю|ей|ёй)|ст\.)\s*(\d+(?:\.\d+)*)', text):
            tail = text[ref.end():ref.end() + 70]
            explicit_code = re.match(r'(?i)\s+(ГК|НК|ТК|КоАП)\s+РФ', tail)
            code = explicit_code.group(1) if explicit_code else own_code.group(1) if own_code and re.match(r'(?i)\s+настоящего\s+Кодекса', tail) else None
            if code is None:
                continue
            if own_article and own_code and own_article.group(1) == ref.group(1) and own_code.group(1).lower() == code.lower():
                continue
            for target in documents:
                if target.document_id == doc.document_id or target.kind != 'law':
                    continue
                if (re.search(r'(?i)статья\s+' + re.escape(ref.group(1)) + r'(?!\d|\.\d)', target.title)
                        and re.search(r'(?i)\b' + re.escape(code) + r'\s+РФ\b', target.title)):
                    relations.append(Relation(doc.document_id, target.document_id, 'references',
                        evidence=(SourceRange(doc.document_id, ref.start(), ref.end()),)))
                    break
            else:
                missing_references.add((code, ref.group(1)))
        if missing_references:
            logger.info('rag_relation missing_references document_id=%s articles=%s',
                        doc.document_id, sorted(missing_references))
    return tuple(docs[d.document_id] for d in documents), tuple(dict.fromkeys(relations))

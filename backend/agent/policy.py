"""Deterministic input grounding and safe, fixed user-facing service messages."""
from datetime import date
import calendar
import re
from legal_types import EventDate, EventPeriod, SearchFilters, Message


KINDS = ('legal_as_of', 'contract_signed', 'specification_signed', 'delivery')
MONTHS = ('января', 'февраля', 'марта', 'апреля', 'мая', 'июня',
          'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря')
MONTH_FORMS = ('январ(?:ь|я|е)', 'феврал(?:ь|я|е)', 'март(?:а|е)?', 'апрел(?:ь|я|е)',
               'ма(?:й|я|е)', 'июн(?:ь|я|е)', 'июл(?:ь|я|е)', 'август(?:а|е)?',
               'сентябр(?:ь|я|е)', 'октябр(?:ь|я|е)', 'ноябр(?:ь|я|е)', 'декабр(?:ь|я|е)')
LABELS = {
    'contract_id': 'номер договора', 'counterparty': 'контрагент',
    'legal_as_of': 'дата, на которую нужно проверить условия',
    'contract_signed': 'дата подписания договора',
    'specification_signed': 'дата подписания спецификации', 'delivery': 'дата поставки',
    'document_revision': 'применимая редакция документа',
    'contract_document': 'текст договора', 'relevant_clause': 'нужное положение документа',
    'penalty_amount': 'данные о размере неустойки', 'other': 'дополнительные сведения по вопросу',
    'verification_failed': 'основания, достаточные для проверки ответа',
}
LEGACY_CODES = {'Номер договора': 'contract_id', 'Дата события': 'legal_as_of',
                'Пункт договора': 'relevant_clause', 'Размер неустойки': 'penalty_amount'}


def normalized(text):
    return re.sub(r'\s+', ' ', text).strip()


def canonical_id(value):
    return normalized(value).casefold().replace('–', '-').replace('—', '-')


def company_identity(value):
    text = normalized(value).casefold().replace('ё', 'е')
    text = text.translate(str.maketrans({'«': ' ', '»': ' ', '"': ' ', '“': ' ', '”': ' ', '„': ' '}))
    match = re.match(r'^(ооо|пао|ао|оао|зао|ип)\s+', text)
    form = match.group(1) if match else None
    text = text[match.end():] if match else text
    text = re.sub(r'\s*[-–—]\s*', '-', text)
    return form, normalized(text)


def same_company(left, right):
    lf, ln = company_identity(left)
    rf, rn = company_identity(right)
    return bool(ln and rn and ln == rn and (not lf or not rf or lf == rf))


def contained(value, source, *, company=False):
    # Full lexical boundaries prevent matching TEST-1 inside TEST-10 or Alpha inside Alpha-Trading.
    if company:
        _, value = company_identity(value)
        source = source.translate(str.maketrans({'«': ' ', '»': ' ', '"': ' ', '“': ' ', '”': ' ', '„': ' '}))
    value, source = canonical_id(value), canonical_id(source)
    return bool(value and re.search(r'(?<![\w/-])' + re.escape(value) + r'(?![\w/-])', source))


def date_in_text(value, text):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        return False
    try:
        parsed = date.fromisoformat(value)
    except (ValueError, TypeError):
        return False
    # Exact dates require day-level evidence; month/year precision is handled separately.
    forms = [value, parsed.strftime('%d.%m.%Y'),
             f'{parsed.day}.{parsed.month}.{parsed.year}',
             f'{parsed.day} {MONTHS[parsed.month - 1]} {parsed.year}']
    return any(contained(form, text.casefold()) for form in forms)


def one_explicit_date(text):
    tokens = re.findall(r'\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\.\d{1,2}\.\d{4}\b|'
                        r'\b\d{1,2}\s+(?:' + '|'.join(MONTHS) + r')\s+\d{4}\b', text.casefold())
    return len(tokens) == 1


def evidence_is_user_text(evidence, user_texts):
    return isinstance(evidence, str) and 0 < len(evidence) <= 500 and any(
        normalized(evidence) in normalized(text) for text in user_texts)


def company_evidence_is_user_text(evidence, user_texts):
    """Quote glyphs may differ around names; names and legal forms may not.

    This applies only to user entity evidence, never to legal source citations.
    """
    if not isinstance(evidence, str):
        return False
    unquote = lambda text: text.translate(str.maketrans({c:' ' for c in '«»"“”„'}))
    return evidence_is_user_text(unquote(evidence), [unquote(text) for text in user_texts])


def user_evidence_texts(question, history):
    """CSV can embed labelled dialogue inside one question field."""
    result = []
    for text in [m.content for m in history if m.role == 'user'] + [question]:
        parts = re.split(r'(?im)^\s*(Пользователь|User|Ассистент|Assistant)\s*:', text)
        if len(parts) == 1:
            result.append(text)
        else:
            result.extend(parts[i + 1].strip() for i in range(1, len(parts), 2)
                          if parts[i].casefold() in ('пользователь', 'user'))
    return result


def split_dialogue(question, history):
    """Normalize the explicit CSV dialogue format without trusting assistant facts.

    Only a complete dialogue starting with a user and ending with a user is split.
    Ordinary text and malformed/trailing assistant messages stay unchanged.
    """
    parts = re.split(r'(?im)^\s*(Пользователь|User|Ассистент|Assistant)\s*:', question)
    if parts[0].strip() or len(parts) < 7:
        return question, list(history)
    turns = [Message('user' if parts[i].casefold() in ('пользователь', 'user') else 'assistant',
                     parts[i+1].strip()) for i in range(1, len(parts), 2)]
    if (turns[0].role != 'user' or turns[-1].role != 'user'
            or not any(t.role == 'assistant' for t in turns)
            or any(not t.content for t in turns)):
        return question, list(history)
    return turns[-1].content, [*history, *turns[:-1]]


def date_kind_grounded(kind, evidence):
    text = evidence.casefold()
    signature = bool(re.search(r'подпис|заключ', text))
    if kind == 'specification_signed':
        return signature and 'спецификац' in text
    if kind == 'contract_signed':
        return signature and 'договор' in text and 'спецификац' not in text
    if kind == 'delivery':
        return bool(re.search(r'поставк|поставлен|поставили|доставлен|доставили|упд', text))
    if signature or 'спецификац' in text or 'поставк' in text:
        return False
    return bool(re.search(r'по состоянию на|на дату|условия на|срок на|редакци[\w ]* на', text))


def grounded_period(item, user_texts):
    if (not isinstance(item, dict) or item.get('kind') not in KINDS
            or not evidence_is_user_text(item.get('evidence'), user_texts)
            or not date_kind_grounded(item['kind'], item['evidence'])):
        return None
    evidence, precision, value = item['evidence'], item.get('precision'), item.get('value')
    text = normalized(evidence).casefold()
    try:
        if precision == 'month' and isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}', value):
            year, month = map(int, value.split('-'))
            if not 1 <= month <= 12 or one_explicit_date(text):
                return None
            matches = [(i + 1, m.group(1)) for i, form in enumerate(MONTH_FORMS)
                       for m in re.finditer(r'\b' + form + r'\s+(\d{4})\b', text)]
            if matches != [(month, str(year))]:
                return None
            start = date(year, month, 1).isoformat()
            end = date(year, month, calendar.monthrange(year, month)[1]).isoformat()
        elif precision == 'year' and isinstance(value, str) and re.fullmatch(r'\d{4}', value):
            if (not re.search(r'\b' + value + r'\s+год\w*\b', text)
                    or len(re.findall(r'\b\d{4}\b', text)) != 1
                    or re.search(r'\b\d{1,2}[.-]\d{1,2}', text)
                    or any(re.search(r'\b' + form + r'\b', text) for form in MONTH_FORMS)):
                return None
            start, end = date(int(value), 1, 1).isoformat(), date(int(value), 12, 31).isoformat()
        elif precision == 'range':
            start, end = item.get('start'), item.get('end')
            if (not date_in_text(start, evidence) or not date_in_text(end, evidence)
                    or not re.search(r'\bс\b.+\bпо\b|\bмежду\b.+\bи\b', text)):
                return None
            if start > end:
                return None
        else:
            return None
    except (ValueError, TypeError):
        return None
    return EventPeriod(item['kind'], start, end, precision, evidence)


def explicit_period_candidates(user_texts):
    """Conservative fallback for an omitted month/year, never an invented day.

    Reuse the same evidence validator as model extraction. Multiple event kinds,
    explicit days and ambiguous dates in a sentence are deliberately not inferred.
    """
    result = []
    for text in user_texts:
        for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
            if not sentence.strip() or len(sentence) > 500:
                continue
            # This fallback only recovers literal, positive period statements.
            # Bounds, negations and uncertain questions require model analysis.
            if re.search(r'\b(?:не|ли|до|после|ранее|позднее|раньше|позже|неизвестно|возможно)\b', sentence.casefold()):
                continue
            if 'договор' in sentence.casefold() and 'спецификац' in sentence.casefold():
                continue
            kinds = [kind for kind in KINDS if date_kind_grounded(kind, sentence)]
            if len(kinds) != 1:
                continue
            for month, form in enumerate(MONTH_FORMS, 1):
                for match in re.finditer(r'\b'+form+r'\s+(\d{4})\b', sentence.casefold()):
                    item = {'kind': kinds[0], 'precision': 'month',
                            'value': f'{match.group(1)}-{month:02d}', 'evidence': sentence.strip()}
                    if grounded_period(item, user_texts) is not None:
                        result.append(item)
            if not any(re.search(r'\b'+form+r'\b', sentence.casefold()) for form in MONTH_FORMS):
                for match in re.finditer(r'\b(\d{4})\s+год\w*\b', sentence.casefold()):
                    item = {'kind': kinds[0], 'precision': 'year',
                            'value': match.group(1), 'evidence': sentence.strip()}
                    if grounded_period(item, user_texts) is not None:
                        result.append(item)
    return result[:16]


def explicit_date_candidates(user_texts):
    """Recover an omitted exact event date, with the same conservative evidence rules."""
    result = []
    for text in user_texts:
        for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
            if (not sentence.strip() or len(sentence) > 500
                    or re.search(r'\b(?:не|ли|до|после|ранее|позднее|раньше|позже|неизвестно|возможно)\b',sentence.casefold())
                    or not one_explicit_date(sentence)
                    or ('договор' in sentence.casefold() and 'спецификац' in sentence.casefold())):
                continue
            kinds = [kind for kind in KINDS if date_kind_grounded(kind,sentence)]
            if len(kinds) != 1:
                continue
            iso = re.search(r'\b\d{4}-\d{2}-\d{2}\b',sentence)
            numeric = re.search(r'\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b',sentence)
            russian = re.search(r'\b(\d{1,2})\s+('+'|'.join(MONTHS)+r')\s+(\d{4})\b',sentence.casefold())
            try:
                value = (date.fromisoformat(iso.group()) if iso else
                         date(int(numeric[3]),int(numeric[2]),int(numeric[1])) if numeric else
                         date(int(russian[3]),MONTHS.index(russian[2])+1,int(russian[1])) if russian else None)
            except ValueError:
                continue
            if value is not None:
                result.append({'kind':kinds[0],'value':value.isoformat(),'evidence':sentence.strip()})
    return result[:16]


def grounded_analysis(raw, question, user_texts):
    def mapping(value):
        # Some compatible models return a singleton list instead of an object.
        # Accept only this unambiguous shape; evidence validation below is unchanged.
        if isinstance(value, dict):
            return value
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
            return value[0]
        return {}
    filters = mapping(raw.get('filters'))
    evidence = mapping(raw.get('filter_evidence'))
    values, rejected = {}, False
    for name in ('contract_id', 'counterparty'):
        value, quote = filters.get(name), evidence.get(name)
        if value is None:
            values[name] = None
            continue
        evidence_valid = (company_evidence_is_user_text(quote, user_texts) if name == 'counterparty'
                          else evidence_is_user_text(quote, user_texts))
        valid = (isinstance(value, str) and len(value) <= 200
                 and evidence_valid
                 and contained(value, quote, company=name == 'counterparty'))
        if valid and name == 'counterparty' and company_identity(value)[0]:
            # An explicit legal form must match the evidence.
            stripped_quote = quote.translate(str.maketrans({'«': ' ', '»': ' ', '"': ' ', '“': ' ', '”': ' ', '„': ' '}))
            stripped_value = value.translate(str.maketrans({'«': ' ', '»': ' ', '"': ' ', '“': ' ', '”': ' ', '„': ' '}))
            valid = contained(stripped_value, stripped_quote)
        values[name] = value if valid else None
        rejected |= not valid
    proposed_dates = raw.get('dates', [])
    if proposed_dates == [] and raw.get('periods',[]) == [] and not filters.get('event_date'):
        proposed_dates = explicit_date_candidates(user_texts)
    if not isinstance(proposed_dates, list) or len(proposed_dates) > 16:
        proposed_dates, rejected = [], True
    dates = []
    for item in proposed_dates:
        valid = (isinstance(item, dict) and item.get('kind') in KINDS
                 and evidence_is_user_text(item.get('evidence'), user_texts)
                 and one_explicit_date(item['evidence'])
                 and date_in_text(item.get('value'), item['evidence'])
                 and date_kind_grounded(item['kind'], item['evidence']))
        if valid:
            fact = EventDate(item['kind'], item['value'], item['evidence'])
            if fact not in dates:
                dates.append(fact)
        else:
            rejected = True
    # Legacy event_date is accepted only with evidence that explicitly identifies legal_as_of.
    if filters.get('event_date'):
        value, quote = filters['event_date'], evidence.get('event_date')
        if (evidence_is_user_text(quote, user_texts) and one_explicit_date(quote) and date_in_text(value, quote)
                and date_kind_grounded('legal_as_of', quote)):
            dates.append(EventDate('legal_as_of', value, quote))
        else:
            rejected = True
    proposed_periods = raw.get('periods', [])
    # Fill omissions only. Do not silently replace a conflicting/invalid model fact.
    if proposed_periods == [] and raw.get('dates', []) == []:
        proposed_periods = explicit_period_candidates(user_texts)
    if not isinstance(proposed_periods, list) or len(proposed_periods) > 16:
        proposed_periods, rejected = [], True
    periods = []
    for item in proposed_periods:
        period = grounded_period(item, user_texts)
        if period is None:
            rejected = True
        elif period not in periods:
            periods.append(period)
    # Intersect compatible precision levels; reject disjoint event intervals.
    conflicting = set()
    for kind in KINDS:
        intervals = [(f.value, f.value) for f in dates if f.kind == kind]
        intervals += [(p.start, p.end) for p in periods if p.kind == kind]
        if intervals and max(a for a, _ in intervals) > min(b for _, b in intervals):
            conflicting.add(kind)
    rejected |= bool(conflicting)
    dates = tuple(f for f in dates if f.kind not in conflicting)
    periods = tuple(p for p in periods if p.kind not in conflicting)
    as_of = next((f.value for f in dates if f.kind == 'legal_as_of'), None)
    validity_event = 'legal_as_of' if as_of or any(p.kind == 'legal_as_of' for p in periods) else None
    proposed_event = raw.get('validity_event')
    validity_evidence = raw.get('validity_evidence')
    historical_question = bool(re.search(
        r'нужно ли было|требовал\w* ли|на момент|на дату|действовал|тогда', question.casefold()))
    if proposed_event is None and historical_question and not conflicting:
        event_kinds = {f.kind for f in (*dates, *periods)}
        if len(event_kinds) == 1:
            proposed_event = next(iter(event_kinds))
            validity_evidence = question
    if proposed_event is not None and proposed_event != 'legal_as_of':
        historical = (evidence_is_user_text(validity_evidence, user_texts)
            and bool(re.search(r'нужно ли было|требовал\w* ли|на момент|на дату|действовал|тогда',
                               validity_evidence.casefold())))
        if (proposed_event in KINDS and historical
                and any(f.kind == proposed_event for f in (*dates, *periods))):
            if validity_event is None:
                validity_event = proposed_event
        else:
            rejected = True
    result = SearchFilters(**values, event_date=as_of, dates=dates, periods=periods,
                           validity_event=validity_event)
    fallback = '\n'.join(user_texts)[-12000:]
    query = raw.get('query', raw.get('search_query'))
    if rejected or not isinstance(query, str) or not query.strip() or len(query) > 12000:
        query = fallback
    # Subsequent stages receive grounded fields instead of raw extraction output.
    safe = {'query': query, 'filters': {'contract_id': result.contract_id,
            'counterparty': result.counterparty, 'event_date': as_of},
            'dates': [f.__dict__ for f in dates], 'periods': [p.__dict__ for p in periods],
            'validity_event': validity_event, 'rejected_constraints': rejected}
    safe['answer_scope'] = ('historical' if validity_event else 'unspecified_date'
        if historical_question or re.search(r'сегодня|сейчас|на данный момент|на текущую дату', question.casefold())
        else 'document_content')
    return safe, result, fallback


def missing_codes(values):
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        if isinstance(value, str):
            code = LEGACY_CODES.get(value, value)
            if code in LABELS and code not in result:
                result.append(code)
    return result[:8]


def missing_labels(values):
    return [LABELS[code] for code in missing_codes(values)]


def clarification_text(codes):
    labels = missing_labels(codes)
    return ('Уточните, пожалуйста: ' + '; '.join(labels) + '.') if labels else (
        'Уточните, пожалуйста, какой договор или документ и какие обстоятельства относятся к вопросу.')

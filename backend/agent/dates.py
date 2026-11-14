"""Date applicability uses explicit event types; signatures are not legal-as-of dates."""
from datetime import date
import re
from legal_types import DateCondition
from .policy import KINDS, canonical_id, date_in_text, normalized, same_company


def validate_fragment(f):
    from legal_types import Fragment
    if not isinstance(f, Fragment) or any(not isinstance(v, str) or not v.strip()
            for v in (f.chunk_id, f.document_id, f.title, f.text)):
        raise ValueError('Invalid RAG fragment')
    for name in ('clause', 'contract_id', 'counterparty', 'revision', 'valid_from',
                 'valid_to', 'amends_document_id', 'counterparty_id'):
        value = getattr(f, name)
        if value is not None and (not isinstance(value, str) or len(value) > 500):
            raise ValueError('Invalid RAG metadata')
    for value in (f.valid_from, f.valid_to):
        if value:
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
                raise ValueError('ISO date required')
            date.fromisoformat(value)
    if f.valid_from and f.valid_to and f.valid_from > f.valid_to:
        raise ValueError('Invalid validity interval')
    if len(f.title) > 1000:
        raise ValueError('RAG fragment too large')
    if (f.start_char is None) != (f.end_char is None):
        raise ValueError('Source offsets must both be known or unknown')
    if f.start_char is not None and (type(f.start_char) is not int
            or type(f.end_char) is not int or not 0 <= f.start_char < f.end_char
            or f.end_char - f.start_char != len(f.text)):
        raise ValueError('Invalid source character range')
    if not isinstance(f.amended_clauses, (tuple, list)) or any(
            not isinstance(c, str) or not c or len(c) > 100 for c in f.amended_clauses):
        raise ValueError('Invalid amended clauses')
    if not isinstance(f.date_conditions, (tuple, list)):
        raise ValueError('Invalid date conditions')
    for condition in f.date_conditions:
        if (not isinstance(condition, DateCondition) or condition.event_kind not in KINDS
                or condition.operator not in ('gt', 'ge', 'lt', 'le', 'eq')
                or not isinstance(condition.evidence, str)
                or not condition.evidence.strip()
                or normalized(condition.evidence) not in normalized(f.text)
                or not date_in_text(condition.value, condition.evidence)):
            raise ValueError('Invalid date condition evidence')


def condition_state(fragment, filters):
    missing, failed = [], False
    for condition in fragment.date_conditions:
        interval = event_interval(filters, condition.event_kind)
        if interval is None:
            missing.append(condition.event_kind)
            continue
        lo, hi = interval
        boundary = condition.value
        # True only if every possible date satisfies the condition; false if none do.
        all_true = {'gt': lo > boundary, 'ge': lo >= boundary, 'lt': hi < boundary,
                    'le': hi <= boundary, 'eq': lo == hi == boundary}[condition.operator]
        all_false = {'gt': hi <= boundary, 'ge': hi < boundary, 'lt': lo >= boundary,
                     'le': lo > boundary, 'eq': boundary < lo or boundary > hi}[condition.operator]
        failed |= all_false
        if not all_true and not all_false:
            missing.append(condition.event_kind)
    return ('not_applicable' if failed else 'unknown' if missing else 'applicable'), list(dict.fromkeys(missing))


def event_interval(filters, kind):
    intervals = [(f.value, f.value) for f in filters.dates if f.kind == kind]
    intervals += [(p.start, p.end) for p in filters.periods if p.kind == kind]
    if kind == 'legal_as_of' and filters.event_date:
        intervals.append((filters.event_date, filters.event_date))
    if not intervals:
        return None
    lo, hi = max(a for a, _ in intervals), min(b for _, b in intervals)
    return (lo, hi) if lo <= hi else None


def validity_interval(filters):
    return event_interval(filters, filters.validity_event or 'legal_as_of')


def applicable(fragments, filters):
    """Evidence eligible for claims; never use this subset to pack model context."""
    return [f for f in fragments if applicability(f, filters)['status'] != 'not_applicable']


def applicability(fragment, filters):
    """Technical assessment alongside the unchanged source, with unknown boundaries."""
    f = fragment
    interval = validity_interval(filters)
    reasons, unknown = [], []
    if filters.contract_id and f.contract_id and canonical_id(filters.contract_id) != canonical_id(f.contract_id):
        reasons.append('contract_mismatch')
    if filters.counterparty and f.counterparty and not same_company(filters.counterparty, f.counterparty):
        reasons.append('counterparty_mismatch')
    if interval and ((f.valid_from and interval[1] < f.valid_from)
                     or (f.valid_to and interval[0] > f.valid_to)):
        reasons.append('outside_validity')
    state, required = condition_state(f, filters)
    if state == 'not_applicable':
        reasons.append('condition_not_met')
    unknown.extend(required)
    for name in ('valid_from', 'valid_to'):
        if getattr(f, name) is None:
            unknown.append(name)
    if interval is None:
        unknown.append(filters.validity_event or 'legal_as_of')
    return {'status': 'not_applicable' if reasons else 'unknown' if unknown else 'applicable',
            'reasons': reasons, 'unknown': list(dict.fromkeys(unknown))}


def related_fragments(selected, all_fragments):
    """Expand links in both directions, without fuzzy entity matching."""
    result = list(selected)
    while True:
        docs = {f.document_id for f in result}
        parents = {f.amends_document_id for f in result if f.amends_document_id}
        added = []
        for f in all_fragments:
            if f in result:
                continue
            same_contract = any(f.contract_id and s.contract_id
                and canonical_id(f.contract_id) == canonical_id(s.contract_id)
                and not (f.counterparty_id and s.counterparty_id and f.counterparty_id != s.counterparty_id)
                and not (f.counterparty and s.counterparty and not same_company(f.counterparty, s.counterparty))
                for s in result)
            if f.document_id in docs | parents or f.amends_document_id in docs or same_contract:
                added.append(f)
        if not added:
            return result
        result.extend(added)


def conflicting_revisions(fragments):
    for i, f in enumerate(fragments):
        for other in fragments[i + 1:]:
            if (f.revision and other.revision and f.revision != other.revision
                    and not f.amends_document_id and not other.amends_document_id
                    and (f.document_id == other.document_id or
                         (f.contract_id and other.contract_id
                          and canonical_id(f.contract_id) == canonical_id(other.contract_id)))):
                return True
    return False


def temporal_missing(candidate, fragments, filters):
    """Only cited affected clauses trigger deterministic date clarification."""
    index = {f.chunk_id: f for f in fragments}
    used = {c['chunk_id'] for claim in candidate['claims'] for c in claim['citations']}
    missing = []
    interval = validity_interval(filters)
    if interval:
        for chunk_id in used:
            f = index[chunk_id]
            if ((f.valid_from and interval[0] < f.valid_from <= interval[1])
                    or (f.valid_to and interval[0] <= f.valid_to < interval[1])):
                missing.append(filters.validity_event or 'legal_as_of')
    for amendment in fragments:
        state, required = condition_state(amendment, filters)
        if state != 'unknown':
            continue
        affected = any(index[c].document_id == amendment.amends_document_id
                       and index[c].clause in amendment.amended_clauses for c in used)
        if amendment.chunk_id in used or affected:
            missing.extend(required)
    return list(dict.fromkeys(missing))

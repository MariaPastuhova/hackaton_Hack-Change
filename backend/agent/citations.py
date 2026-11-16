"""Exact citation references. Anchors select source text; they do not prove claims."""
import re


def citation_options(documents, *, max_characters=20000, max_options=160):
    options, size = [], 0
    for document in documents:
        for match in re.finditer(r'[^\r\n]+', document['text']):
            quote = match.group().strip()
            # Long paragraphs remain available unchanged in documents. The catalog
            # is an auxiliary, bounded convenience, never a replacement evidence set.
            if not 15 <= len(quote) <= 2000:
                continue
            if len(options) >= max_options or size+len(quote) > max_characters:
                return options
            options.append({'quote_id': f'q{len(options)+1}',
                            'chunk_id': document['chunk_id'], 'quote': quote})
            size += len(quote)
    return options


def resolve_citations(candidate, options):
    index = {option['quote_id']: option for option in options}
    if not isinstance(candidate.get('claims'), list):
        return candidate
    claims = []
    for claim in candidate['claims']:
        if not isinstance(claim, dict) or not isinstance(claim.get('citations'), list):
            claims.append(claim)
            continue
        citations = []
        for citation in claim['citations']:
            if not isinstance(citation, dict) or 'quote_id' not in citation:
                citations.append(citation)
                continue
            quote_id = citation['quote_id']
            option = index.get(quote_id) if isinstance(quote_id, str) else None
            if option and citation.get('chunk_id', option['chunk_id']) == option['chunk_id']:
                citations.append({'chunk_id': option['chunk_id'], 'quote': option['quote']})
            else:
                # An unknown or cross-source reference must fail exact validation,
                # even when the response also supplies plausible free-form text.
                citations.append({'chunk_id': citation.get('chunk_id', ''), 'quote': None})
        claims.append({**claim, 'citations': citations})
    return {**candidate, 'claims': claims}

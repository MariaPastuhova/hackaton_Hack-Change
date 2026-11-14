"""Bounded legal assistant pipeline, shared by CSV and web adapters."""
from dataclasses import asdict, replace
import re
import time
from legal_types import (AgentResult, Citation, Fragment, LanguageModel, Message,
                         Retriever, SearchFilters, RetrievalLimitError)
from .llm_client import (ModelError, DeadlineExceeded, ModelConfig,
                         request_messages, request_body)
from .config import AgentConfig
from .context import ContextLimitError, check_context
from .policy import (grounded_analysis, user_evidence_texts, missing_codes,
                          missing_labels, clarification_text)
from .dates import (validate_fragment, applicable, applicability,
                    conflicting_revisions, temporal_missing)


class PipelineError(ValueError):
    pass


def strings(value) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise PipelineError('Expected string list')
    return value


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def validate_candidate(candidate: dict, fragments: list[Fragment]) -> list[str]:
    """Exact quotes after whitespace normalization, with no fuzzy matching."""
    errors = []
    index = {f.chunk_id: f for f in fragments}
    if candidate.get('status') not in ('answered', 'partial'):
        errors.append('Invalid status')
    claims = candidate.get('claims')
    if not isinstance(claims, list) or not claims:
        return errors + ['No supported claims']
    if len(claims) > 30:
        return errors + ['Too many claims']
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get('text'), str) or not claim['text'].strip():
            errors.append('Invalid claim')
            continue
        citations = claim.get('citations')
        if not isinstance(citations, list) or not citations:
            errors.append('Claim has no citations')
            continue
        for citation in citations:
            if not isinstance(citation, dict):
                errors.append('Invalid citation')
                continue
            chunk_id, quote = citation.get('chunk_id'), citation.get('quote')
            fragment = index.get(chunk_id) if isinstance(chunk_id, str) else None
            if fragment is None:
                errors.append('Unknown source')
            elif not isinstance(quote, str) or not normalize(quote) or normalize(quote) not in normalize(fragment.text):
                errors.append('Quote is not an exact excerpt of the source')
    try:
        strings(candidate.get('missing_information', []))
    except PipelineError:
        errors.append('Invalid missing_information')
    return errors


class LegalAgent:
    def __init__(self, retriever: Retriever, model: LanguageModel, top_k: int | None = None,
                 *, config: AgentConfig | None = None):
        config = config or AgentConfig()
        if top_k is not None:
            config = replace(config, retrieval_top_k=top_k)
        self.config = config
        self.retriever, self.model, self.top_k = retriever, model, config.retrieval_top_k

    def _call(self, stage, payload, deadline=None):
        self._check_deadline(deadline)
        model_config = getattr(self.model, 'config', None)
        if not isinstance(model_config, ModelConfig):
            model_config = ModelConfig('', '', '')
        base = dict(payload)
        if 'documents' in base:
            base['documents'] = []
        if 'source_applicability' in base:
            base['source_applicability'] = {}
        check_context(self.config, model_config.max_tokens,
            request_messages(stage, payload), request_messages(stage, base),
            request_body(model_config, stage, payload), request_body(model_config, stage, base),
            model_config.max_request_bytes)
        bounded = getattr(self.model, 'complete_with_deadline', None)
        result = bounded(stage, payload, deadline) if callable(bounded) else self.model.complete(stage, payload)
        self._check_deadline(deadline)
        if not isinstance(result, dict):
            raise PipelineError('Model response must be an object')
        return result

    @staticmethod
    def _check_deadline(deadline):
        if deadline is not None and time.monotonic() >= deadline:
            raise DeadlineExceeded('Processing time budget exhausted')

    def answer_with_deadline(self, question, history, deadline):
        return self.answer(question, history, deadline=deadline)

    def answer(self, question: str, history: list[Message] | None = None, *, deadline=None) -> AgentResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be nonempty')
        history = list(history or [])
        if any(not isinstance(m, Message) or m.role not in ('user', 'assistant') or not isinstance(m.content, str) for m in history):
            raise ValueError('history must contain user/assistant Message objects')
        if len(question) + sum(len(m.content) for m in history) > 60_000:
            raise ValueError('Question and history exceed 60000 characters')
        payload = {'question': question, 'history': [asdict(m) for m in history]}
        count = 0
        try:
            raw = self._call('analyze', payload, deadline)
            analysis, grounded_filters, fallback_query = grounded_analysis(
                raw, question, user_evidence_texts(question, history))
            search_filters = grounded_filters
            query = analysis['query']
            search_top_k = self.top_k
            # Keep each semantic query's complete set separately. A size retry
            # replaces that set; stable IDs are checked even against replaced data.
            sets = {}
            seen: dict[str, Fragment] = {}
            semantic_searches = 0
            repair_budget = [1]
            while True:
                self._check_deadline(deadline)
                count += 1
                try:
                    found = self._search(query, search_filters, search_top_k, deadline, seen)
                except RetrievalLimitError as exc:
                    self._check_deadline(deadline)
                    larger = exc.required_top_k if exc.required_top_k is not None else max(16, search_top_k * 2)
                    if count < 2 and search_top_k < larger <= 30:
                        search_top_k = larger
                        continue
                    return AgentResult('insufficient_evidence',
                        'Для проверки ответа нужна полная группа связанных источников, '
                        'которая не помещается в лимит поиска. Уточните вопрос.',
                        search_count=count, verification='retrieval_limit')
                key = (query, search_filters)
                sets[key] = found
                fragments = {f.chunk_id: f for group in sets.values() for f in group}
                search_allowed = count < 2 and semantic_searches < 1
                if search_allowed and not applicable(list(fragments.values()), grounded_filters):
                    query, search_filters = fallback_query, SearchFilters()
                    search_top_k = self.top_k
                    semantic_searches += 1
                    continue
                try:
                    assessment = self._call('assess', {**payload, 'analysis': analysis,
                        'documents': [asdict(f) for f in fragments.values()],
                        'source_applicability': {f.chunk_id: applicability(f, grounded_filters)
                                                 for f in fragments.values()},
                        'search_allowed': search_allowed}, deadline)
                    decision = assessment.get('decision')
                    if decision not in ('answer', 'partial', 'search', 'clarify', 'insufficient'):
                        raise PipelineError('Invalid assessment')
                    if decision == 'search' and search_allowed:
                        query = assessment.get('query')
                        if not isinstance(query, str) or not query.strip():
                            raise PipelineError('Invalid follow-up query')
                        search_top_k = self.top_k
                        semantic_searches += 1
                        continue
                    return self._finish_answer(payload, analysis, assessment, fragments,
                                               grounded_filters, count, deadline, repair_budget)
                except ContextLimitError as exc:
                    self._check_deadline(deadline)
                    if not exc.retryable or count >= 2 or search_top_k <= 1 or not found:
                        raise
                    # Ask RAG for a smaller complete set. Never truncate fragments
                    # or reuse a candidate verified against a different source set.
                    search_top_k = max(1, min(search_top_k // 2, len(found) // 2))
                    continue
        except (DeadlineExceeded, TimeoutError):
            return AgentResult('insufficient_evidence',
                'Не удалось завершить проверку ответа в отведённое время.',
                search_count=count, verification='time_limit')
        except ContextLimitError:
            return AgentResult('insufficient_evidence',
                'Объём данных превышает лимит обработки. Уточните вопрос или сократите историю диалога.',
                search_count=count, verification='context_limit')
        except (ModelError, PipelineError, ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError):
            # Technical failures return a fixed message without exception details.
            return AgentResult('insufficient_evidence',
                'Не удалось завершить проверку ответа из-за технической ошибки. Повторите запрос позже.',
                search_count=count, verification='technical_error')

    def _search(self, query, filters, top_k, deadline, seen):
        bounded = getattr(self.retriever, 'search_with_deadline', None)
        found = (bounded(query, filters, top_k, deadline)
                 if callable(bounded) and deadline is not None
                 else self.retriever.search(query, filters, top_k))
        self._check_deadline(deadline)
        if not isinstance(found, list) or len(found) > top_k:
            raise PipelineError('RAG violated result limit')
        batch_ids = set()
        for fragment in found:
            validate_fragment(fragment)
            if fragment.chunk_id in batch_ids:
                raise PipelineError('Duplicate source identifier in RAG result')
            batch_ids.add(fragment.chunk_id)
            if fragment.chunk_id in seen and seen[fragment.chunk_id] != fragment:
                raise PipelineError('Conflicting source identifiers')
            seen[fragment.chunk_id] = fragment
        return found

    def _finish_answer(self, payload, analysis, assessment, fragments,
                       grounded_filters, count, deadline, repair_budget):
        decision = assessment['decision']
        missing = missing_codes(assessment.get('missing_information', []))
        requested_clarification = decision == 'clarify'
        if decision == 'clarify':
            # Selected evidence can support a partial answer alongside clarification.
            ids = assessment.get('selected_chunk_ids', [])
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in fragments for i in ids):
                return self._clarify(count, missing)
            decision = 'partial'
        if decision not in ('answer', 'partial'):
            return self._insufficient(count, missing)
        selected_ids = strings(assessment.get('selected_chunk_ids', []))
        if not selected_ids or any(i not in fragments for i in selected_ids):
            raise PipelineError('Invalid selected sources')
        # RAG returns complete evidence sets. Selection is a hint, never a filter.
        selected = list(fragments.values())
        eligible = applicable(selected, grounded_filters)
        if not eligible:
            return self._insufficient(count, ['relevant_clause'])
        if conflicting_revisions(eligible):
            return self._clarify(count, [grounded_filters.validity_event or 'legal_as_of'])
        ineligible_ids = {f.chunk_id for f in selected} - {f.chunk_id for f in eligible}
        drafting = {**payload, 'analysis': analysis, 'assessment': assessment,
                    'documents': [asdict(f) for f in selected],
                    'source_applicability': {f.chunk_id: applicability(f, grounded_filters) for f in selected}}
        candidate = self._call('draft', drafting, deadline)
        for attempt in range(2):
            errors = validate_candidate(candidate, selected)
            if not errors and any(c['chunk_id'] in ineligible_ids
                    for claim in candidate['claims'] for c in claim['citations']):
                errors.append('Claim cites an inapplicable source')
            if decision == 'partial' and candidate.get('status') == 'answered':
                candidate['status'] = 'partial'
            if not errors:
                retained, required_dates = [], []
                for claim in candidate['claims']:
                    required = temporal_missing({'claims': [claim]}, eligible, grounded_filters)
                    if required:
                        required_dates.extend(required)
                    else:
                        retained.append(claim)
                if required_dates:
                    missing = missing_codes(missing + required_dates)
                    if not retained:
                        return self._clarify(count, missing)
                    candidate = {**candidate, 'claims': retained, 'status': 'partial',
                        'missing_information': missing_codes(candidate.get('missing_information', []) + missing)}
                verification = self._call('verify', {**drafting, 'candidate': candidate}, deadline)
                issues = strings(verification.get('issues', []))
                if verification.get('supported') is not True or issues:
                    errors = issues or ['Semantic verification failed']
            if not errors:
                return self._render(candidate, selected, count, missing)
            if attempt == 0 and repair_budget[0] > 0:
                repair_budget[0] -= 1
                candidate = self._call('repair', {**drafting, 'candidate': candidate, 'issues': errors}, deadline)
            else:
                break
        if requested_clarification:
            return self._clarify(count, missing)
        return self._insufficient(count, ['verification_failed'])

    @staticmethod
    def _clarify(count, codes):
        return AgentResult('needs_clarification', clarification_text(codes),
                           missing_information=missing_labels(codes), search_count=count,
                           verification='template_checked')

    @staticmethod
    def _insufficient(count, missing):
        missing = missing_labels(missing)
        answer = 'В найденных документах недостаточно оснований для подтверждённого ответа.'
        if missing:
            answer += ' Не хватает: ' + '; '.join(missing)
        return AgentResult('insufficient_evidence', answer[:10000],
                           missing_information=missing, search_count=count, verification='template_checked')

    @staticmethod
    def _render(candidate, fragments, count, missing):
        index = {f.chunk_id: f for f in fragments}
        used, citations, lines = {}, [], []
        for claim in candidate['claims']:
            refs = []
            for c in claim['citations']:
                f = index[c['chunk_id']]
                used[f.chunk_id] = f
                citations.append(Citation(f.chunk_id, c['quote']))
                label = f.title + (f', п. {f.clause}' if f.clause else '')
                label += f' [источник {f.chunk_id}]'
                if label not in refs:
                    refs.append(label)
            lines.append(claim['text'].strip() + ' (' + '; '.join(refs) + ')')
        raw_missing = candidate.get('missing_information', [])
        codes = missing_codes(missing + raw_missing)
        if raw_missing and not missing_codes(raw_missing):
            codes = missing_codes(codes + ['other'])
        missing = missing_labels(codes)
        if missing:
            lines.append('Не хватает данных: ' + '; '.join(missing))
        answer = '\n'.join(lines)
        if len(answer) > 10000:
            raise PipelineError('Answer exceeds submission limit')
        return AgentResult('partial' if missing else candidate['status'], answer,
                           list(used.values()), citations, missing, count, 'passed')

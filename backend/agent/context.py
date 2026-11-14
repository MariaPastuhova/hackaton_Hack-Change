"""Replaceable token estimate and full-stage context accounting.

This byte heuristic is not a DeepSeek tokenizer. Instructions, JSON framing and
source metadata are counted, with an additional reserve for estimation error.
"""
import json
import math


class ContextLimitError(ValueError):
    def __init__(self, message, *, retryable=True):
        super().__init__(message)
        self.retryable = retryable


def estimate_tokens(text: str) -> int:
    """Conservative approximate count: one token per three serialized UTF-8 bytes."""
    return math.ceil(len(text.encode('utf-8')) / 3)


def check_context(config, max_tokens, messages, base_messages, body, base_body, max_request_bytes):
    """Base input contains all non-source fields, including candidate and issues."""
    total = estimate_tokens(json.dumps(messages, ensure_ascii=False))
    base = estimate_tokens(json.dumps(base_messages, ensure_ascii=False))
    sources = max(0, total - base)
    # Ten percent of estimated input, at least 1024 tokens, is left unused.
    reserve = max(1024, math.ceil(total * .1))
    base_reserve = max(1024, math.ceil(base * .1))
    if base + max_tokens + base_reserve > config.llm_context_window:
        raise ContextLimitError('Stage input exceeds context window without sources', retryable=False)
    if len(base_body) > max_request_bytes:
        raise ContextLimitError('Stage request exceeds byte limit without sources', retryable=False)
    available = min(config.rag_context_tokens,
                    config.llm_context_window - base - max_tokens - reserve)
    if sources > available or len(body) > max_request_bytes:
        raise ContextLimitError('Complete source sets exceed stage context budget',
                                retryable=sources > 0)

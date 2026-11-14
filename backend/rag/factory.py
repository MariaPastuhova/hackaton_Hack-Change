"""CSV/application adapter. No environment reads or network activity on import."""
from dataclasses import replace
import os
from pathlib import Path

from legal_types import Retriever
from .clients import ProxyClient
from .config import ProxyConfig, RagConfig, resolve_kb_path
from .contracts import check_deadline
from .service import create_rag


def create_retriever(*, data_dir: Path, deadline: float) -> Retriever:
    check_deadline(deadline)
    config = RagConfig.from_env(os.environ)
    config = replace(config, kb_path=resolve_kb_path(data_dir, config.kb_path))
    client = None
    try:
        if config.search_mode != 'bm25' or config.rerank_enabled:
            proxy = ProxyConfig.from_env(os.environ, require_embeddings=config.search_mode != 'bm25',
                                         require_rerank=config.rerank_enabled)
            client = ProxyClient(proxy)
        service = create_rag(config, client, deadline=deadline)
        if client is not None:
            service._owned_resources.append(client)
        return service
    except BaseException:
        if client is not None:
            client.close()
        raise

"""Synchronous legal retrieval. Importing the package performs no initialization."""
__all__ = ['RagService', 'create_rag', 'create_retriever']


def __getattr__(name):
    # Keep config/resolver imports usable by preflight without loading the search stack.
    if name == 'create_retriever':
        from .factory import create_retriever
        return create_retriever
    if name in ('RagService', 'create_rag'):
        from .service import RagService, create_rag
        return {'RagService': RagService, 'create_rag': create_rag}[name]
    raise AttributeError(name)

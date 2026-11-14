"""Legal agent shared by CSV and HTTP adapters."""
from .service import LegalAgent
from .factory import create_agent

__all__ = ['LegalAgent', 'create_agent']

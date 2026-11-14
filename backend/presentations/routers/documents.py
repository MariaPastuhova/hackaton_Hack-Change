"""Read-only source inspection, separate from the agent's Retriever contract."""
from fastapi import APIRouter, Depends, HTTPException

from presentations.dependencies import get_rag

router = APIRouter(prefix='/documents', tags=['documents'])


@router.get('/{document_id}')
def document(document_id: str, rag=Depends(get_rag)):
    source = rag.index.documents.get(document_id)
    if source is None:
        raise HTTPException(status_code=404, detail='Document not found')
    return {'document_id': source.document_id, 'title': source.title,
            'source_filename': source.source_filename, 'text': source.raw_text}

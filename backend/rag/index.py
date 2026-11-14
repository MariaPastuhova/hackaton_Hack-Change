"""Validated local snapshots, published atomically; no index writes on search."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from legal_types import DateCondition
from .contracts import (Document, IndexedChunk, ModelUnavailableError, Relation,
                        SourceRange, StructuralNode, check_deadline)
from .ingestion import (CHUNKER_VERSION, DOCX_VERSION, LEXICAL_VERSION, METADATA_VERSION,
                        PARSER_VERSION, link_documents, load_documents, parse_structure, split_into_chunks)

logger = logging.getLogger(__name__)
FORMAT_VERSION = 1


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


def normalize_vectors(value, rows=None):
    try:
        vectors = np.asarray(value, dtype=np.float32)
    except (ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError('Invalid embedding matrix') from exc
    if (vectors.ndim != 2 or not vectors.shape[0] or not vectors.shape[1]
            or rows is not None and vectors.shape[0] != rows or not np.isfinite(vectors).all()):
        raise RuntimeError('Invalid embedding matrix shape or values')
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise RuntimeError('Embedding vectors must have finite nonzero norms')
    return (vectors / norms[:, None]).astype(np.float32)


@dataclass(frozen=True)
class RagIndex:
    documents: Mapping[str, Document]
    structures: Mapping[str, StructuralNode]
    chunks: tuple[IndexedChunk, ...]
    embeddings: np.ndarray | None
    relations: tuple[Relation, ...]
    manifest: Mapping[str, Any]

    def __post_init__(self):
        object.__setattr__(self, 'documents', MappingProxyType(dict(self.documents)))
        object.__setattr__(self, 'structures', MappingProxyType(dict(self.structures)))
        object.__setattr__(self, 'manifest', MappingProxyType(dict(self.manifest)))
        if self.embeddings is not None:
            self.embeddings.setflags(write=False)


def _document(value):
    value = dict(value)
    value['date_conditions'] = tuple(DateCondition(**v) for v in value['date_conditions'])
    value['metadata_evidence'] = tuple((name, SourceRange(**r)) for name, r in value['metadata_evidence'])
    value['suspicious_ranges'] = tuple(SourceRange(**v) for v in value['suspicious_ranges'])
    for name in ('amended_clauses', 'external_links'):
        value[name] = tuple(value[name])
    return Document(**value)


def _relation(value):
    value = dict(value)
    value['affected_clauses'] = tuple(value['affected_clauses'])
    value['conditions'] = tuple(DateCondition(**v) for v in value['conditions'])
    value['evidence'] = tuple(SourceRange(**v) for v in value['evidence'])
    return Relation(**value)


class LocalIndexStore:
    def load(self, path, expected):
        path = Path(path)
        manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError('Incompatible RAG snapshot')
        files = {'documents.jsonl', 'chunks.jsonl', 'relations.json'}
        if manifest['dense_available']:
            files.add('embeddings.npy')
        if set(manifest['checksums']) != files:
            raise ValueError('Incomplete RAG snapshot')
        for name in files:
            if sha256((path / name).read_bytes()).hexdigest() != manifest['checksums'][name]:
                raise ValueError('Corrupted RAG snapshot')
        documents, structures = {}, {}
        for line in (path / 'documents.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            doc = _document(row['document'])
            if doc.document_id in documents:
                raise ValueError('Duplicate document ID in snapshot')
            documents[doc.document_id] = doc
            for value in row['structures']:
                node = StructuralNode(**value)
                if (node.node_id in structures or node.document_id != doc.document_id
                        or not 0 <= node.start_char < node.end_char <= len(doc.raw_text)):
                    raise ValueError('Invalid structure in snapshot')
                structures[node.node_id] = node
        chunks = []
        for line in (path / 'chunks.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            row['lexical_tokens'] = tuple(row['lexical_tokens'])
            chunk = IndexedChunk(**row)
            doc = documents[chunk.document_id]
            if (chunk.parent_id not in structures
                    or not 0 <= chunk.start_char < chunk.end_char <= len(doc.raw_text)):
                raise ValueError('Invalid chunk in snapshot')
            chunks.append(chunk)
        if (not chunks or [c.chunk_id for c in chunks] != manifest['chunk_ids']
                or len(set(manifest['chunk_ids'])) != len(chunks)
                or _hash([c.embedding_text for c in chunks]) != manifest['embedding_fingerprint']):
            raise ValueError('Invalid snapshot row order or fingerprint')
        relations = tuple(_relation(v) for v in json.loads((path / 'relations.json').read_text(encoding='utf-8')))
        if any(r.source_id not in documents or r.target_id not in documents for r in relations):
            raise ValueError('Invalid relation in snapshot')
        embeddings = None
        if manifest['dense_available']:
            embeddings = np.load(path / 'embeddings.npy', allow_pickle=False)
            if (embeddings.dtype != np.float32 or embeddings.shape != (len(chunks), manifest['dimension'])
                    or not np.isfinite(embeddings).all()
                    or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)):
                raise ValueError('Invalid snapshot vectors')
        elif manifest['dimension'] is not None:
            raise ValueError('Invalid lexical snapshot')
        return RagIndex(documents, structures, tuple(chunks), embeddings, relations, manifest)

    def save(self, index, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.' + path.name + '-', dir=path.parent))
        try:
            with (temporary / 'documents.jsonl').open('w', encoding='utf-8', newline='\n') as stream:
                for doc in index.documents.values():
                    stream.write(_json({'document': asdict(doc), 'structures': [asdict(n) for n in
                        index.structures.values() if n.document_id == doc.document_id]}) + '\n')
            (temporary / 'chunks.jsonl').write_text(''.join(_json(asdict(c)) + '\n' for c in index.chunks), encoding='utf-8')
            (temporary / 'relations.json').write_text(_json([asdict(r) for r in index.relations]), encoding='utf-8')
            if index.embeddings is not None:
                np.save(temporary / 'embeddings.npy', index.embeddings, allow_pickle=False)
            manifest = dict(index.manifest)
            manifest['checksums'] = {p.name: sha256(p.read_bytes()).hexdigest() for p in temporary.iterdir()}
            (temporary / 'manifest.json').write_text(_json(manifest), encoding='utf-8')
            self.load(temporary, {'index_key': manifest['index_key'], 'format_version': FORMAT_VERSION})
            # Serialize publishers. All files are verified before exposing the directory.
            with (path.parent / ('.' + path.name + '.lock')).open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                old = None
                if path.exists():
                    old = Path(tempfile.mkdtemp(prefix='.old-', dir=path.parent))
                    old.rmdir()
                    os.replace(path, old)
                try:
                    os.replace(temporary, path)
                except BaseException:
                    if old is not None:
                        os.replace(old, path)
                    raise
                finally:
                    if old is not None and old.exists():
                        shutil.rmtree(old)
            return self.load(path, {'index_key': manifest['index_key']})
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


def load_or_build_index(kb_path, config, models, deadline=None):
    check_deadline(deadline)
    documents = load_documents(kb_path, deadline)
    corpus_hash = _hash([(d.source_filename, d.content_hash) for d in documents])
    documents, relations = link_documents(documents)
    structures, chunks = {}, []
    for doc in documents:
        check_deadline(deadline)
        nodes = parse_structure(doc)
        structures.update((n.node_id, n) for n in nodes)
        chunks.extend(split_into_chunks(doc, nodes, config))
    if not chunks or not any(c.lexical_tokens for c in chunks):
        raise RuntimeError('Knowledge base has no searchable ranges')
    expected = dict(format_version=FORMAT_VERSION, corpus_hash=corpus_hash,
        parser_version=PARSER_VERSION, chunker_version=CHUNKER_VERSION, metadata_version=METADATA_VERSION,
        lexical_version=LEXICAL_VERSION, docx_version=DOCX_VERSION,
        chunker='structural' if config.chunker == 'common' else config.chunker,
        chunk_sizes=[config.chunk_target_chars, config.chunk_max_chars, config.chunk_overlap_chars],
        embedding_model=config.emb_model, embedding_fingerprint=_hash([c.embedding_text for c in chunks]),
        chunk_ids=[c.chunk_id for c in chunks], dtype='float32', normalization='l2')
    expected['index_key'] = _hash(expected)
    path = Path(config.index_dir) / expected['index_key']
    store = LocalIndexStore()
    index = None
    if path.exists():
        try:
            index = store.load(path, expected)
        except Exception as exc:
            logger.warning('rag_index rebuilding_invalid_snapshot error=%s', type(exc).__name__)
    check_deadline(deadline)
    if index is not None and (index.embeddings is not None or config.search_mode == 'bm25'):
        return index
    embeddings = None
    # A metadata/lexical-only change can reuse vectors if the actual model, row IDs
    # and full model inputs are identical. Dimension alone is never compatibility.
    if config.search_mode != 'bm25' and Path(config.index_dir).is_dir():
        compatible = {key: expected[key] for key in ('format_version', 'embedding_model',
                      'embedding_fingerprint', 'chunk_ids', 'dtype', 'normalization')}
        for candidate in sorted(Path(config.index_dir).iterdir()):
            check_deadline(deadline)
            if candidate == path or not candidate.is_dir() or candidate.name.startswith('.'):
                continue
            try:
                previous = store.load(candidate, compatible)
                if previous.embeddings is not None:
                    embeddings = previous.embeddings
                    break
            except Exception:
                continue
    if config.search_mode != 'bm25':
        if models is None:
            raise ValueError('Dense retrieval requires a model client')
        try:
            batches = []
            for offset in range(0, len(chunks) if embeddings is None else 0, config.embed_batch_size):
                check_deadline(deadline)
                batch = chunks[offset:offset + config.embed_batch_size]
                batches.append(normalize_vectors(models.embed([c.embedding_text for c in batch], deadline), len(batch)))
                check_deadline(deadline)
            if batches:
                embeddings = np.concatenate(batches, axis=0)
        except ModelUnavailableError:
            check_deadline(deadline)
            if config.search_mode == 'dense':
                raise RuntimeError('Dense index could not be prepared') from None
            logger.warning('rag_index dense_unavailable fallback=bm25')
    check_deadline(deadline)
    manifest = dict(expected, dense_available=embeddings is not None,
                    dimension=int(embeddings.shape[1]) if embeddings is not None else None)
    index = RagIndex({d.document_id: d for d in documents}, structures, tuple(chunks), embeddings, relations, manifest)
    index = store.save(index, path)
    check_deadline(deadline)
    return index

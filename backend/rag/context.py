"""Expand anchors into complete, original source ranges before applying top_k."""
from collections import defaultdict
import re

from legal_types import Fragment, RetrievalLimitError
from .contracts import EvidenceGroup, SourceRange
from .ingestion import range_id


_CONDITION = re.compile(r'\b(?:если|кроме|исключени[ея]|за\s+исключением|при\s+условии|только\s+при|'
                        r'не\s+(?:применя[ею]тся|распространя[ею]тся)|однако)\b', re.I)


def merge_ranges(ranges):
    """Union overlapping ranges of the same concrete document, preserving source order."""
    bydoc = defaultdict(list)
    for r in ranges:
        bydoc[r.document_id].append(r)
    result = []
    for docid, items in bydoc.items():
        merged = []
        for r in sorted(items, key=lambda r: (r.start_char, r.end_char)):
            if merged and r.start_char <= merged[-1].end_char:
                previous = merged[-1]
                merged[-1] = SourceRange(docid, previous.start_char, max(previous.end_char, r.end_char))
            else:
                merged.append(r)
        result.extend(merged)
    return tuple(result)


class EvidenceExpander:
    def __init__(self, index, config):
        self.index, self.config = index, config
        self.chunks = {c.chunk_id: c for c in index.chunks}
        self.nodes_by_document = defaultdict(list)
        self.conditions_by_parent = defaultdict(list)
        self.relations_by_document = defaultdict(list)
        for node in index.structures.values():
            if node.kind != 'paragraph':
                self.nodes_by_document[node.document_id].append(node)
            elif _CONDITION.search(index.documents[node.document_id].raw_text[node.start_char:node.end_char]):
                self.conditions_by_parent[node.parent_id].append(
                    SourceRange(node.document_id, node.start_char, node.end_char))
        for relation in index.relations:
            self.relations_by_document[relation.source_id].append(relation)
            if relation.kind != 'references':
                self.relations_by_document[relation.target_id].append(relation)

    def _range(self, docid, start, end):
        doc = self.index.documents[docid]
        if self.config.context_mode == 'documents' or (
                self.config.context_mode == 'parent' and len(doc.raw_text) <= self.config.whole_doc_max_chars):
            return [SourceRange(docid, 0, len(doc.raw_text))]
        nodes = self.nodes_by_document[docid]
        containing = [n for n in nodes if n.start_char <= start and end <= n.end_char]
        parent = min(containing, key=lambda n: n.end_char - n.start_char)
        chunks_mode = self.config.context_mode == 'chunks'
        ranges = [SourceRange(docid, start, end)] if chunks_mode else [SourceRange(docid, parent.start_char, parent.end_char)]
        if chunks_mode:
            # Unnumbered independent paragraphs can share a document parent. That
            # does not make the entire document a continuation of the selected chunk.
            ranges.extend(self.conditions_by_parent.get(parent.node_id, ()))
        # A numbered list inherits its introductory text from all enclosing nodes.
        ancestor = self.index.structures.get(parent.parent_id)
        while ancestor:
            children = [n for n in nodes if n.parent_id == ancestor.node_id]
            prefix_end = min(n.start_char for n in children) if children else ancestor.end_char
            if ancestor.start_char < prefix_end:
                if chunks_mode:
                    # Retain the actual introduction to a list/condition, rather
                    # than every paragraph preceding the first child of a section.
                    paragraphs = [n for n in self.index.structures.values()
                                  if n.kind == 'paragraph' and n.parent_id == ancestor.node_id
                                  and n.end_char <= prefix_end]
                    for paragraph in paragraphs:
                        intro = doc.raw_text[paragraph.start_char:paragraph.end_char]
                        if intro.rstrip().endswith(':') or _CONDITION.search(intro):
                            ranges.append(SourceRange(docid, paragraph.start_char, paragraph.end_char))
                elif ancestor.kind != 'document':
                    ranges.append(SourceRange(docid, ancestor.start_char, prefix_end))
            ancestor = self.index.structures.get(ancestor.parent_id)
        # Keep parseable application conditions with the rule; unknown conditions remain
        # in the complete parent text rather than being guessed or evaluated here.
        for name, evidence in doc.metadata_evidence:
            if name == 'date_condition' and doc.kind in ('amendment', 'letter'):
                ranges.append(evidence)
        return ranges

    def _target_ranges(self, docid, clauses):
        doc = self.index.documents[docid]
        matching = [n for n in self.nodes_by_document[docid] if n.locator in clauses]
        if not matching:
            return [SourceRange(docid, 0, len(doc.raw_text))]
        ranges = []
        for node in matching:
            ranges.extend(self._range(docid, node.start_char, node.end_char))
        return ranges

    def expand(self, hits, filters):
        groups = []
        for hit in hits:
            chunk = self.chunks[hit.chunk_id]
            ranges = self._range(chunk.document_id, chunk.start_char, chunk.end_char)
            # Direct edges only. In particular, references do not recursively pull a graph.
            for relation in self.relations_by_document.get(chunk.document_id, ()):
                if chunk.document_id == relation.target_id:
                    nodes = [n for n in self.nodes_by_document[chunk.document_id]
                             if n.locator in relation.affected_clauses]
                    if relation.affected_clauses and nodes and not any(
                            r.start_char < n.end_char and n.start_char < r.end_char
                            for r in ranges if r.document_id == chunk.document_id for n in nodes):
                        continue
                    target_id = relation.source_id
                    target_clauses = ()
                else:
                    if relation.kind == 'references' and not any(
                            e.document_id == r.document_id and e.start_char < r.end_char and r.start_char < e.end_char
                            for e in relation.evidence for r in ranges):
                        continue
                    target_id = relation.target_id
                    target_clauses = relation.affected_clauses
                ranges.extend(self._target_ranges(target_id, target_clauses))
                ranges.extend(relation.evidence)
            # An added source may itself have a known modifier. Preserve that modifier
            # without traversing further references or chains of historical revisions.
            processed = {chunk.document_id}
            while True:
                pending = {r.document_id for r in ranges} - processed
                if not pending:
                    break
                for docid in sorted(pending):
                    processed.add(docid)
                    for relation in self.relations_by_document.get(docid, ()):
                        if relation.kind not in ('amends', 'supplements'):
                            continue
                        target_id = relation.target_id if docid == relation.source_id else relation.source_id
                        if docid == relation.target_id and relation.affected_clauses:
                            affected = [n for n in self.nodes_by_document[docid] if n.locator in relation.affected_clauses]
                            if affected and not any(r.document_id == docid and r.start_char < n.end_char and n.start_char < r.end_char
                                                    for r in ranges for n in affected):
                                continue
                        ranges.extend(self._target_ranges(target_id, relation.affected_clauses if docid == relation.source_id else ()))
                        ranges.extend(relation.evidence)
            groups.append(EvidenceGroup(merge_ranges(ranges), chunk.chunk_id))
        return groups

    def select_groups(self, groups, top_k):
        selected = ()
        minimum = None
        for group in groups:
            complete = merge_ranges(group.ranges)
            minimum = min(minimum, len(complete)) if minimum is not None else len(complete)
            proposed = merge_ranges((*selected, *complete))
            if len(proposed) <= top_k:
                selected = proposed
        if groups and not selected:
            raise RetrievalLimitError(minimum)
        return [self.fragment(r) for r in selected]

    def fragment(self, source_range):
        r = source_range
        doc = self.index.documents[r.document_id]
        text = doc.raw_text[r.start_char:r.end_char]
        containing = [n for n in self.nodes_by_document[r.document_id]
                      if n.start_char <= r.start_char and r.end_char <= n.end_char]
        node = min(containing, key=lambda n: (n.end_char - n.start_char, n.kind == 'document'))
        return Fragment(chunk_id=range_id(r.document_id, r.start_char, r.end_char),
            document_id=r.document_id, title=doc.title, text=text, clause=node.locator,
            contract_id=doc.contract_id, counterparty=doc.counterparty, counterparty_id=doc.counterparty_id,
            revision=doc.revision, valid_from=doc.valid_from, valid_to=doc.valid_to,
            amends_document_id=doc.amends_document_id, amended_clauses=doc.amended_clauses,
            date_conditions=tuple(c for c in doc.date_conditions if c.evidence in text),
            start_char=r.start_char, end_char=r.end_char)

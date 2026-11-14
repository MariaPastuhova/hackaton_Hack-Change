"""Prepare a snapshot or inspect retrieval with the same production factory."""
import argparse
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import time

from legal_types import SearchFilters
from rag.factory import create_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(os.getenv('DATA_DIR', 'data')))
    parser.add_argument('--query', help='Omit to only prepare/load the index')
    parser.add_argument('--top-k', type=int, default=8)
    parser.add_argument('--contract-id')
    parser.add_argument('--counterparty')
    parser.add_argument('--as-of')
    parser.add_argument('--time-budget', type=float, default=1050)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if not 0 < args.time_budget <= 1140:
        parser.error('--time-budget must be between 0 and 1140 seconds')
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    deadline = time.monotonic() + args.time_budget
    service = create_retriever(data_dir=args.data_dir, deadline=deadline)
    try:
        if args.query:
            fragments = service.search_with_deadline(args.query,
                SearchFilters(contract_id=args.contract_id, counterparty=args.counterparty, event_date=args.as_of),
                args.top_k, deadline)
            result = [asdict(f) for f in fragments]
        else:
            result = dict(service.index.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        service.close()


if __name__ == '__main__':
    main()

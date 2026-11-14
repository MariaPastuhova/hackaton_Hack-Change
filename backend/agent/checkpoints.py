"""Atomic checkpoint replacement with bounded retries for transient Windows locks."""
from pathlib import Path
import time


def atomic_replace(source, target):
    for attempt in range(3):
        try:
            Path(source).replace(target)
            return
        except PermissionError:
            if attempt == 2:
                raise
            time.sleep(.05 * (attempt + 1))

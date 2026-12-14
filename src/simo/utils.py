from pathlib import Path
from typing import Iterable
from contextlib import contextmanager
import tempfile
import os
import gzip

def atomic_write(target: Path, data: Iterable[str], mode: str = "w") -> None:
    """Write data atomically using temp file + rename"""
    target.parent.mkdir(parents=True, exist_ok=True)

    # Use mkstemp for unique temp names
    fd, temp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    temp_path = Path(temp_path)

    try:
        # If writing in text mode, specify encoding
        if "b" in mode:
            with os.fdopen(fd, mode) as fh:
                for chunk in data:
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
        else:
            with os.fdopen(fd, mode, encoding="utf-8") as fh:
                for chunk in data:
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
        temp_path.replace(target)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()  # Cleanup on failure
        raise


@contextmanager
def aggregated_writer(path: Path):
    """Context manager that appends to an aggregated output file.

    Opens the file in append mode, creating it if it doesn't exist.
    Automatically uses gzip compression when path ends with .gz.

    Args:
        path: Output file path (supports .gz extension for compression)

    Yields:
        TextIO: File handle open for appending
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    use_compression = path.suffix.lower() == '.gz'

    if use_compression:
        with gzip.open(path, 'at', encoding='utf-8') as f:
            yield f
    else:
        with open(path, 'a', encoding='utf-8') as f:
            yield f
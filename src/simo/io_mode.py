"""
I/O strategies for writing MSAs.
This module defines the `OutputMode` enum, which specifies how generated MSAs should be handled:
- `SPLIT`: Each MSA is written to a separate file (e.g., `msa_0.fasta`, `msa_1.fasta`, ...).
- `AGGREGATE`: All MSAs are written to a single file.
- `NONE`: MSAs are kept in memory only, not written to disk.

"""

from enum import Enum


class OutputMode(str, Enum):
    """Where should each generated MSA go?"""

    SPLIT = "split"
    AGGREGATE = "aggregate"
    NONE = "none"

    def __str__(self) -> str:
        return str(self.value)

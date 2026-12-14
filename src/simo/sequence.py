"""Clean sequence implementations optimized for SIMO's evolution patterns.

Sequence for branch sequences, SuperSequence for global position tracking.
"""
from typing import List, Dict
import numpy as np


class Sequence:
    """
    Lightweight sequence optimized for branch evolution.

    Used for individual branch sequences during evolution. Optimized for:
    - Fast copying (each child copies parent sequence)
    - Moderate insertions/deletions per branch
    - Simple, debuggable implementation
    """

    def __init__(self, data: List[int]):
        if not isinstance(data, list):
            raise TypeError("data must be a list")
        self.data = data.copy()
        self._length = len(self.data)  # Cache length for O(1) access

    @classmethod
    def create_numeric(cls, length: int, dtype=None) -> "Sequence":
        """Create a sequence with consecutive numeric positions"""
        if not isinstance(length, int):
            raise TypeError(f"length must be an integer, got {type(length)}")
        if length < 0:
            raise ValueError("length must be non-negative")

        # Convert to appropriate numpy dtype first, then convert to list
        if dtype is None:
            dtype = cls._get_optimal_dtype(length)

        data = np.arange(length, dtype=dtype).tolist()
        return cls(data)

    @staticmethod
    def _get_optimal_dtype(length: int):
        """Determine optimal numpy dtype based on sequence size"""
        if length <= 255:
            return np.uint8
        elif length <= 65535:
            return np.uint16
        else:
            return np.uint32

    def copy(self) -> "Sequence":
        """Create a deep copy of the sequence"""
        new_seq = Sequence(self.data)
        new_seq._length = self._length  # Preserve cached length
        return new_seq

    def insert(self, position: int, values: List[int]) -> None:
        """Insert values at specified position"""
        if not isinstance(values, list):
            raise TypeError("values must be a list")
        if position < 0:
            raise ValueError("position cannot be negative")
        if position > self._length:
            raise ValueError(f"position {position} exceeds sequence length {self._length}")

        self.data[position:position] = values
        self._length += len(values)  # Update cached length

    def delete(self, start: int, end: int) -> None:
        """Delete values from start to end (inclusive)"""
        if start < 0:
            raise ValueError("start cannot be negative")
        if end < 0:
            raise ValueError("end cannot be negative")
        if start > end:
            raise ValueError("start cannot be greater than end")
        if not self.data:
            return
        if start >= self._length:
            raise ValueError(f"start {start} exceeds sequence length {self._length}")

        # Clamp end to sequence bounds
        end = min(end, self._length - 1)
        deleted_count = end - start + 1
        del self.data[start:end+1]
        self._length -= deleted_count  # Update cached length

    def __len__(self) -> int:
        return self._length  # O(1) cached lookup instead of O(n)

    def __getitem__(self, index: int) -> int:
        return self.data[index]

    def __repr__(self) -> str:
        return f"Sequence({self.data})"


class SuperSequence(Sequence):
    """
    Extended sequence with O(1) position lookup for global coordinate system.

    Used for the global super_sequence that tracks all positions across all branches.
    Optimized for:
    - Frequent insertions (from all branches)
    - Never shrinks (positions persist forever)
    - Fast O(1) position lookup (critical for insertion logic)
    - Immediate duplicate detection (fail fast)
    """

    def __init__(self, data: List[int]):
        if not isinstance(data, list):
            raise TypeError("data must be a list")

        self.data = data.copy()
        self._length = len(self.data)  # Cache length for O(1) access
        self._max_position = max(self.data) if self.data else -1  # Cache max position for O(1) access
        self.position_map: Dict[int, int] = {}

        # Build position map and validate no duplicates
        for idx, val in enumerate(self.data):
            if val in self.position_map:
                raise ValueError(f"Duplicate value {val} at positions {self.position_map[val]} and {idx}")
            self.position_map[val] = idx

    @classmethod
    def create_numeric(cls, length: int, dtype=None) -> "SuperSequence":
        """Create a sequence with consecutive numeric positions"""
        if not isinstance(length, int):
            raise TypeError(f"length must be an integer, got {type(length)}")
        if length < 0:
            raise ValueError("length must be non-negative")

        # Convert to appropriate numpy dtype first, then convert to list
        if dtype is None:
            dtype = cls._get_optimal_dtype(length)

        data = np.arange(length, dtype=dtype).tolist()
        return cls(data)

    def copy(self) -> "SuperSequence":
        """Create a deep copy of the sequence including position map"""
        # Create new instance without rebuilding position_map
        result = SuperSequence.__new__(SuperSequence)
        result.data = self.data.copy()
        result._length = self._length  # Preserve cached length
        result._max_position = self._max_position  # Preserve cached max position
        result.position_map = self.position_map.copy()
        return result

    def insert(self, position: int, values: List[int]) -> None:
        """Insert values at specified position, maintaining position map"""
        if not isinstance(values, list):
            raise TypeError("values must be a list")
        if position < 0:
            raise ValueError("position cannot be negative")
        if position > self._length:
            raise ValueError(f"position {position} exceeds sequence length {self._length}")
        if not values:
            return

        # Validate no duplicates in new values
        for val in values:
            if val in self.position_map:
                raise ValueError(f"Cannot insert duplicate value {val} - already exists at position {self.position_map[val]}")

        # Insert into data
        self.data[position:position] = values
        num_values = len(values)
        self._length += num_values

        # Update position map for the inserted block and shifted tail.
        end_insert = position + num_values
        self.position_map.update(zip(values, range(position, end_insert)))
        self.position_map.update(
            zip(self.data[end_insert:self._length], range(end_insert, self._length))
        )

        # Update max_position if any new value exceeds current max
        if values:
            max_new_value = max(values)
            if max_new_value > self._max_position:
                self._max_position = max_new_value

    def get_index(self, value: int) -> int:
        """O(1) lookup of value's position - raises KeyError if not found"""
        return self.position_map[value]

    @property
    def max_position(self) -> int:
        """Return the highest position value currently in the sequence - O(1) cached lookup"""
        return self._max_position

    def delete(self, start: int, end: int) -> None:
        """SuperSequence does not support deletion - it only grows"""
        raise NotImplementedError("SuperSequence does not support deletion (append-only)")

    def to_sequence(self) -> Sequence:
        """Convert to lightweight Sequence for branch evolution"""
        return Sequence(self.data)

    def validate_consistency(self) -> None:
        """Validate that position_map is consistent with data"""
        if len(self.position_map) != self._length:
            raise ValueError(f"position_map size {len(self.position_map)} != data size {self._length}")

        for value, pos in self.position_map.items():
            if pos < 0 or pos >= self._length:
                raise ValueError(f"Invalid position {pos} for value {value}")
            if self.data[pos] != value:
                raise ValueError(f"position_map says {value} is at {pos}, but data[{pos}] = {self.data[pos]}")

    def __repr__(self) -> str:
        return f"SuperSequence({self.data})"

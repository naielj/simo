import logging
import numpy as np
from simo.config import SimulationConfig
from simo.sequence import Sequence, SuperSequence

logger = logging.getLogger(__name__)

# Constants for validation
MAX_BRANCH_LENGTH = 1000.0  # Maximum safe branch length to prevent infinite loops
MIN_SEQUENCE_LENGTH_WARNING = 10  # Minimum sequence length before warning


class SequenceEvolver:
    """
    Defines a class to simulate evolutionary processes on genetic sequences. The class is designed
    to evolve sequences along branches using stochastic processes derived from Gillespie algorithm,
    including random insertions and deletions. The behaviour is customizable through a configuration
    object and random number generator.

    This class helps in studying sequence evolution by simulating stochastic events that shapen the
    sequence through insertions, deletions, and probabilistic transitions. Indel rates can be
    configured, and truncated Zipf distributions are utilized for probabilistic sampling of insertion
    and deletion lengths.
    """

    def __init__(self, config: "SimulationConfig", rng: np.random.Generator):
        # Validate constructor parameters
        if config is None:
            raise ValueError("config parameter is required and cannot be None")
        if not isinstance(config, SimulationConfig):
            raise TypeError(f"config must be a SimulationConfig instance, got {type(config)}")
        if rng is None:
            raise ValueError("rng parameter is required and cannot be None")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator instance, got {type(rng)}")
        
        self.config = config
        self.rng = rng
        self.max_position = config.root_length - 1

    def evolve_branch(
        self,
        sequence: Sequence,
        branch_length: float,
        super_sequence: SuperSequence,
    ) -> Sequence:
        """
        Evolves a given sequence along a branch for a specified branch length, applying insertion
        and deletion operations based on configured rates. simulates the stochastic process of sequence evolution by iteratively applying insertions and deletions until the specified branch length is reached.

        Raises an error if the branch length is negative or if the input sequence is empty. Applies
        indels (insertions and deletions) to the sequence stochastically, considering the configured
        insertion and deletion rates. If the cumulative insertion and deletion rate is zero, the
        original sequence is returned unchanged. The new sequence is modified continuously until
        the cumulative time reaches the specified branch length.

        Parameters:
            sequence (Sequence): The initial sequence to be evolved (Sequence or SuperSequence).
            branch_length (float): The target branch length for evolution, must be positive.
            super_sequence (SuperSequence): The reference sequence to guide insertions.

        Returns:
            Sequence: The evolved sequence after insertions and deletions.

        Raises:
            ValueError: If the branch length is non-positive or the sequence is empty.
        """
        # Validate evolve_branch parameters
        if sequence is None:
            raise ValueError("sequence parameter is required and cannot be None")
        if not isinstance(sequence, Sequence):
            raise TypeError(f"sequence must be a Sequence instance, got {type(sequence)}")
        if super_sequence is None:
            raise ValueError("super_sequence parameter is required and cannot be None")
        if not isinstance(super_sequence, SuperSequence):
            raise TypeError(f"super_sequence must be a SuperSequence instance, got {type(super_sequence)}")
        if branch_length < 0:
            raise ValueError("Branch length must be positive")
        if branch_length > MAX_BRANCH_LENGTH:
            raise ValueError(f"Branch length {branch_length} is too large (max: {MAX_BRANCH_LENGTH}) - risk of infinite loops")
        
        if len(sequence) == 0:
            raise ValueError("Cannot evolve empty sequence")
        
        if len(sequence) < MIN_SEQUENCE_LENGTH_WARNING:
            logger.warning(
                f"Sequence length is less than {MIN_SEQUENCE_LENGTH_WARNING}, evolution may not be meaningful"
            )


        total_time = 0.0
        indel_rate = self.config.insertion_rate + self.config.deletion_rate

        if indel_rate == 0:
            logger.debug(
                "Indel rate is zero, skipping indel evolution, returning original sequence"
            )
            return sequence

        # Convert SuperSequence to Sequence for branch evolution
        if isinstance(sequence, SuperSequence):
            new_sequence = sequence.to_sequence()
        else:
            new_sequence = sequence.copy()

        # Initial deletion length sample
        sampled_deletion_length = self._generate_zipf()

        while total_time < branch_length:
            # (SF)
            sequence_wise_insertion_rate = self.config.insertion_rate * (
                len(new_sequence) + 1
            )
            sequence_wise_deletion_rate = self.config.deletion_rate * (
                len(new_sequence) + (sampled_deletion_length - 1)
            )

            total_rate = sequence_wise_insertion_rate + sequence_wise_deletion_rate

            if total_rate == 0:
                break
            total_time += self.rng.exponential(1 / total_rate)

            if total_time >= branch_length:
                break

            # Sample event type using ratio of rates (SF)
            insertion_probability = sequence_wise_insertion_rate / total_rate

            # Sample event type
            if self.rng.random() < insertion_probability:  # insertion
                self._handle_insertion(new_sequence, super_sequence)
            else:  # deletion
                self._handle_deletion(new_sequence)

                # Resample deletion length for the next event
                sampled_deletion_length = self._generate_zipf()
        
        logger.debug(
            f"Branch length {branch_length} reached with total time {total_time}"
        )
        logger.debug(
            f"Final sequence length: {len(new_sequence)}, "
            f"max position: {super_sequence.max_position}"
        )
        return new_sequence

    def _handle_insertion(
        self, sequence: Sequence, super_sequence: SuperSequence
    ) -> None:
        """
        Handles the insertion of elements into the sequence and super sequence based on certain random
        index and generated length. The method utilizes a Zipf distribution to determine the number
        of new elements to be inserted. Updates are performed on both the sequence and the
        super sequence such that they remain synchronized.

        Parameters:
            sequence (Sequence): The sequence object where new elements will be inserted.
            super_sequence (SuperSequence): The corresponding super sequence where the
                elements of the sequence are indexed and must also be updated.

        Raises:
            None

        Returns:
            None
        """
        # Determine insertion position and super_sequence anchor.
        # When the sequence is empty (fully deleted), insert at position 0 and
        # append to the end of super_sequence -- no anchor exists.  This matches
        # how SailFish and AliSim handle the L=0 case.
        if len(sequence) == 0:
            pos = 0
            super_idx = len(super_sequence)
        elif (pos := int(self.rng.integers(1, len(sequence) + 2) - 1)) < len(sequence):
            # Inserting before position `pos` - use sequence[pos] as anchor
            anchor = sequence[pos]
            try:
                super_idx = super_sequence.get_index(anchor)
            except KeyError:
                logger.error(
                    f"_handle_insertion: Value {anchor} (from sequence at pos {pos}) not found in super_sequence. "
                    f"sequence={sequence.data}, super_sequence={super_sequence.data}"
                )
                raise ValueError(
                    f"Position tracking corrupted during evolution: position {anchor} lost from super_sequence. "
                    f"This indicated a bug in the indel tracking algorithm."
                ) from None
        else:
            # Inserting at end (pos == len(sequence)) - insert AFTER last element
            anchor = sequence[-1]
            try:
                super_idx = super_sequence.get_index(anchor) + 1
            except KeyError:
                logger.error(
                    f"_handle_insertion: Value {anchor} (last element) not found in super_sequence. "
                    f"sequence={sequence.data}, super_sequence={super_sequence.data}"
                )
                raise ValueError(
                    f"Position tracking corrupted during evolution: position {anchor} lost from super_sequence. "
                    f"This indicated a bug in the indel tracking algorithm."
                ) from None

        length = self._generate_zipf()
        start_pos = super_sequence.max_position + 1

        # Check for potential overflow
        if self.config.dtype == np.uint8 and start_pos + length > 255:
            raise ValueError(
                f"Position overflow: sequence has grown beyond uint8 capacity ({start_pos + length} > 255)")
        elif self.config.dtype == np.uint16 and start_pos + length > 65535:
            raise ValueError(
                f"Position overflow: sequence has grown beyond uint16 capacity ({start_pos + length} > 65535)")

        new_positions = np.arange(start_pos, start_pos + length, dtype=self.config.dtype)

        # Convert numpy array to list for new sequence interface
        new_positions_list = new_positions.tolist()
        sequence.insert(pos, new_positions_list)
        super_sequence.insert(super_idx, new_positions_list)

    def _handle_deletion(self, sequence: Sequence) -> None:
        """
        Handles the deletion of a subsequence within an indexed sequence using a probabilistic
        approach. The function generates a deletion length and starting position based on specified
        statistical models, adjusts those parameters to fit within the bounds of the sequence,
        and finally deletes the defined subsequence if the calculated length is valid.

        Parameters
        ----------
        sequence : Sequence
            The sequence from which a subsequence may be deleted. It must support the `delete`
            method to perform indexed deletions.

        Raises
        ------
        None explicitly, but may raise exceptions if the `sequence` object does not meet the
        assumed interface requirements, or if internal operations fail unexpectedly.
        """
        if len(sequence) == 0:
            return

        # Sample deletion length first (SF)
        length = self._generate_zipf()

        # Sample start position (0-indexed SF range)
        # A deletion of length d covers [s, s+d-1]; to overlap [0, L-1] we need
        # s+d-1 >= 0, i.e. s >= 1-d.  Range [1-d, L) gives L+d-1 values,
        # matching the rate factor deletion_rate * (L + d - 1) in evolve_branch().
        low = 1 - length
        high = len(sequence)
        # Guard: unreachable when L >= 1 and d >= 1 (low <= 0 < high),
        # but kept as defensive fallback.
        if low >= high:
            start = 0
        else:
            start = int(self.rng.integers(low, high))
        # Adjust length and position as in SailFish
        if start < 0:
            length = length + start  # Reduce length by the amount we're out of bounds
            start = 0

        # Adjust length if it would exceed sequence end
        if start + length > len(sequence):
            length = len(sequence) - start

        if length <= 0:
            return

        sequence.delete(start, start + length - 1)

    def _generate_zipf(self) -> int:
        """
        Generates a random number following a Zipf distribution with truncation.

        This method generates a random number using the Zipf distribution with
        specified alpha parameter from the configuration. If the generated number
        exceeds a defined truncation limit, the generation is repeated until a valid
        number is produced.

        Returns:
            int: A random number following the truncated Zipf distribution.
        """
        x = self.rng.zipf(self.config.zipf_alpha)
        while x > self.config.truncation:
            x = self.rng.zipf(self.config.zipf_alpha)
        return x
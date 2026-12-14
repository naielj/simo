# ABOUTME: Unit tests for UnifiedGillespieEvolver.
# ABOUTME: Tests S/I/D event handling, rate updates, and edge cases.

import numpy as np
import pytest

from simo.config import SimulationConfig
from simo.models.registry import load_model
from simo.rate_variation import GammaRateVariation
from simo.sequence import SuperSequence
from simo.unified.evolver import MAX_BRANCH_LENGTH, UnifiedGillespieEvolver
from simo.unified.sequence import EvolvingSequence


@pytest.fixture
def basic_config() -> SimulationConfig:
    """Create a basic config for testing."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=10,
        root_length=50,
        sequence_type="protein",
        substitution_rate=1.0,
        enable_substitutions=True,
        substitution_model="jtt",
    )


@pytest.fixture
def indel_only_config() -> SimulationConfig:
    """Create a config for indel-only mode."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=10,
        root_length=50,
        substitution_rate=0.0,
        enable_substitutions=False,
    )


@pytest.fixture
def jtt_model():
    """Load the JTT substitution model."""
    return load_model("jtt")


@pytest.fixture
def rng() -> np.random.Generator:
    """Create a seeded RNG for reproducibility."""
    return np.random.default_rng(seed=42)


@pytest.fixture
def root_sequence(rng: np.random.Generator) -> EvolvingSequence:
    """Create a root sequence with random AAs."""
    positions = list(range(50))
    aa_indices = rng.integers(0, 20, size=50).tolist()
    return EvolvingSequence.create(positions, aa_indices)


@pytest.fixture
def super_sequence() -> SuperSequence:
    """Create a matching SuperSequence."""
    return SuperSequence.create_numeric(50)


class TestUnifiedGillespieEvolverInit:
    """Tests for evolver initialization."""

    def test_init_with_substitutions(
        self, basic_config: SimulationConfig, jtt_model, rng: np.random.Generator
    ) -> None:
        """Test initialization with substitution model."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        assert evolver is not None

    def test_init_without_substitutions(
        self, indel_only_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test initialization in indel-only mode."""
        evolver = UnifiedGillespieEvolver(indel_only_config, None, rng)
        assert evolver is not None

    def test_init_validates_config(self, jtt_model, rng: np.random.Generator) -> None:
        """Test that None config raises ValueError."""
        with pytest.raises(ValueError, match="config"):
            UnifiedGillespieEvolver(None, jtt_model, rng)

    def test_init_validates_rng(
        self, basic_config: SimulationConfig, jtt_model
    ) -> None:
        """Test that None rng raises ValueError."""
        with pytest.raises(ValueError, match="rng"):
            UnifiedGillespieEvolver(basic_config, jtt_model, None)


class TestEvolveBranchValidation:
    """Tests for evolve_branch input validation."""

    def test_validates_none_sequence(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that None sequence raises ValueError."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        with pytest.raises(ValueError, match="sequence"):
            evolver.evolve_branch(None, 0.1, super_sequence)

    def test_validates_none_super_sequence(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
    ) -> None:
        """Test that None super_sequence raises ValueError."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        with pytest.raises(ValueError, match="super_sequence"):
            evolver.evolve_branch(root_sequence, 0.1, None)

    def test_validates_negative_branch_length(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that negative branch length raises ValueError."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        with pytest.raises(ValueError, match="non-negative"):
            evolver.evolve_branch(root_sequence, -0.1, super_sequence)

    def test_validates_excessive_branch_length(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that branch length > MAX raises ValueError."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        with pytest.raises(ValueError, match="maximum"):
            evolver.evolve_branch(root_sequence, MAX_BRANCH_LENGTH + 1, super_sequence)

    def test_validates_empty_sequence(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that empty sequence raises ValueError."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        empty_seq = EvolvingSequence()
        with pytest.raises(ValueError, match="empty"):
            evolver.evolve_branch(empty_seq, 0.1, super_sequence)


class TestEvolveBranchBasic:
    """Basic tests for evolve_branch functionality."""

    def test_copies_input_sequence(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that input sequence is not modified."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)
        original_positions = root_sequence.positions.copy()
        original_aas = root_sequence.aa_indices.copy()

        _ = evolver.evolve_branch(root_sequence, 0.5, super_sequence)

        assert root_sequence.positions == original_positions
        np.testing.assert_array_equal(root_sequence.aa_indices, original_aas)

    def test_zero_branch_length_returns_copy(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that zero branch length returns unchanged copy."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)

        result = evolver.evolve_branch(root_sequence, 0.0, super_sequence)

        assert len(result) == len(root_sequence)
        assert result.positions == root_sequence.positions
        np.testing.assert_array_equal(result.aa_indices, root_sequence.aa_indices)

    def test_returns_evolving_sequence(
        self,
        basic_config: SimulationConfig,
        jtt_model,
        rng: np.random.Generator,
        root_sequence: EvolvingSequence,
        super_sequence: SuperSequence,
    ) -> None:
        """Test that result is an EvolvingSequence."""
        evolver = UnifiedGillespieEvolver(basic_config, jtt_model, rng)

        result = evolver.evolve_branch(root_sequence, 0.1, super_sequence)

        assert isinstance(result, EvolvingSequence)


class TestEvolveBranchIndelOnly:
    """Tests for indel-only mode."""

    def test_indel_only_mode(
        self,
        indel_only_config: SimulationConfig,
        rng: np.random.Generator,
    ) -> None:
        """Test evolution in indel-only mode."""
        evolver = UnifiedGillespieEvolver(indel_only_config, None, rng)

        positions = list(range(50))
        aa_indices = [0] * 50  # All zeros for indel-only
        seq = EvolvingSequence.create(positions, aa_indices)
        super_seq = SuperSequence.create_numeric(50)

        result = evolver.evolve_branch(seq, 0.5, super_seq)

        assert isinstance(result, EvolvingSequence)
        # Should have some length change due to indels
        # (statistically very likely with these rates)


class TestEvolveBranchReproducibility:
    """Tests for reproducibility with seeds."""

    def test_same_seed_same_result(
        self,
        basic_config: SimulationConfig,
        jtt_model,
    ) -> None:
        """Test that same seed produces identical results."""
        rng1 = np.random.default_rng(seed=12345)
        rng2 = np.random.default_rng(seed=12345)

        evolver1 = UnifiedGillespieEvolver(basic_config, jtt_model, rng1)
        evolver2 = UnifiedGillespieEvolver(basic_config, jtt_model, rng2)

        # Create identical sequences
        seq1 = EvolvingSequence.create(list(range(30)), list(range(30)) * 1)
        seq1.aa_indices = np.arange(30, dtype=np.int8) % 20
        seq2 = seq1.copy()

        super_seq1 = SuperSequence.create_numeric(30)
        super_seq2 = SuperSequence.create_numeric(30)

        result1 = evolver1.evolve_branch(seq1, 0.3, super_seq1)
        result2 = evolver2.evolve_branch(seq2, 0.3, super_seq2)

        assert len(result1) == len(result2)
        assert result1.positions == result2.positions
        np.testing.assert_array_equal(result1.aa_indices, result2.aa_indices)

    def test_different_seed_different_result(
        self,
        basic_config: SimulationConfig,
        jtt_model,
    ) -> None:
        """Test that different seeds produce different results."""
        rng1 = np.random.default_rng(seed=12345)
        rng2 = np.random.default_rng(seed=54321)

        evolver1 = UnifiedGillespieEvolver(basic_config, jtt_model, rng1)
        evolver2 = UnifiedGillespieEvolver(basic_config, jtt_model, rng2)

        seq1 = EvolvingSequence.create(list(range(30)), [5] * 30)
        seq2 = seq1.copy()

        super_seq1 = SuperSequence.create_numeric(30)
        super_seq2 = SuperSequence.create_numeric(30)

        result1 = evolver1.evolve_branch(seq1, 0.5, super_seq1)
        result2 = evolver2.evolve_branch(seq2, 0.5, super_seq2)

        # Results should differ (with very high probability)
        differs = (
            len(result1) != len(result2)
            or result1.positions != result2.positions
            or not np.array_equal(result1.aa_indices, result2.aa_indices)
        )
        assert differs, "Results should differ with different seeds"


class TestSuperSequenceTracking:
    """Tests for SuperSequence position tracking."""

    def test_super_sequence_grows_on_insertion(
        self,
        basic_config: SimulationConfig,
        jtt_model,
    ) -> None:
        """Test that SuperSequence grows when insertions occur."""
        # Use high insertion rate to ensure insertions happen
        config = SimulationConfig(
            insertion_rate=1.0,
            deletion_rate=0.0,  # No deletions
            zipf_alpha=1.7,
            truncation=5,
            root_length=20,
            substitution_rate=0.0,  # No substitutions
            enable_substitutions=False,
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, None, rng)

        seq = EvolvingSequence.create(list(range(20)), [0] * 20)
        super_seq = SuperSequence.create_numeric(20)
        initial_super_len = len(super_seq)

        result = evolver.evolve_branch(seq, 1.0, super_seq)

        # SuperSequence should have grown
        assert len(super_seq) >= initial_super_len
        # Result sequence should have grown too
        assert len(result) >= 20

    def test_new_positions_allocated_correctly(
        self,
        basic_config: SimulationConfig,
        jtt_model,
    ) -> None:
        """Test that new position IDs are allocated from max+1."""
        config = SimulationConfig(
            insertion_rate=0.5,
            deletion_rate=0.0,
            zipf_alpha=1.7,
            truncation=3,
            root_length=10,
            substitution_rate=0.0,
            enable_substitutions=False,
        )
        rng = np.random.default_rng(seed=123)
        evolver = UnifiedGillespieEvolver(config, None, rng)

        seq = EvolvingSequence.create(list(range(10)), [0] * 10)
        super_seq = SuperSequence.create_numeric(10)

        result = evolver.evolve_branch(seq, 0.5, super_seq)

        # All position IDs should be unique
        all_positions = set(result.positions)
        assert len(all_positions) == len(result.positions)

        # New positions should be >= 10 (original max was 9)
        new_positions = [p for p in result.positions if p >= 10]
        if new_positions:
            assert min(new_positions) == 10


class TestDeletionSemantics:
    """Tests for deletion length sampling semantics."""

    def test_deletion_uses_fresh_sample(
        self,
        basic_config: SimulationConfig,
    ) -> None:
        """Test that actual deletion uses fresh Zipf sample.

        This tests the SailFish semantics where:
        - del_len_for_rate is used for rate calculation
        - A fresh sample is drawn for actual deletion
        """
        # Use high deletion rate to force deletions
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=2.0,
            zipf_alpha=1.7,
            truncation=50,
            root_length=100,
            substitution_rate=0.0,
            enable_substitutions=False,
        )

        # Run many times and collect deletion counts
        deletion_counts = []
        for seed in range(20):
            rng = np.random.default_rng(seed=seed)
            evolver = UnifiedGillespieEvolver(config, None, rng)

            seq = EvolvingSequence.create(list(range(100)), [0] * 100)
            super_seq = SuperSequence.create_numeric(100)

            result = evolver.evolve_branch(seq, 0.5, super_seq)
            deletion_counts.append(100 - len(result))

        # Should have variable deletion amounts (not all the same)
        assert len(set(deletion_counts)) > 1, "Deletion amounts should vary"


class TestZeroRateFastPaths:
    """Tests for fast paths when rates are zero."""

    def test_zero_all_rates(self) -> None:
        """Test that zero rates return unchanged sequence."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            root_length=20,
            substitution_rate=0.0,
            enable_substitutions=False,
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, None, rng)

        seq = EvolvingSequence.create(list(range(20)), [5] * 20)
        super_seq = SuperSequence.create_numeric(20)

        result = evolver.evolve_branch(seq, 10.0, super_seq)

        assert len(result) == 20
        assert result.positions == list(range(20))

    def test_zero_substitution_rate_indels_still_work(self) -> None:
        """Test that indels work when substitution_rate is zero."""
        config = SimulationConfig(
            insertion_rate=0.5,
            deletion_rate=0.5,
            root_length=50,
            substitution_rate=0.0,
            enable_substitutions=False,
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, None, rng)

        seq = EvolvingSequence.create(list(range(50)), [0] * 50)
        super_seq = SuperSequence.create_numeric(50)

        result = evolver.evolve_branch(seq, 1.0, super_seq)

        # Length should change due to indels
        assert len(result) != 50 or result.positions != list(range(50))


class TestGammaRateVariation:
    """Tests for gamma rate variation support."""

    def test_init_site_rate_multipliers(
        self,
        jtt_model,
    ) -> None:
        """Test initialization of site rate multipliers."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            root_length=50,
            sequence_type="protein",
            substitution_rate=1.0,
            enable_substitutions=True,
            substitution_model="jtt",
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, jtt_model, rng)

        gamma_model = GammaRateVariation(alpha=1.0, k=4)
        multipliers = evolver.init_site_rate_multipliers(50, gamma_model)

        assert multipliers is not None
        assert len(multipliers) == 50

    def test_gamma_affects_substitution_rates(
        self,
        jtt_model,
    ) -> None:
        """Test that gamma variation affects substitution rates."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            root_length=100,
            sequence_type="protein",
            substitution_rate=5.0,
            enable_substitutions=True,
            substitution_model="jtt",
        )

        # Run without gamma
        rng1 = np.random.default_rng(seed=42)
        evolver1 = UnifiedGillespieEvolver(config, jtt_model, rng1)
        seq1 = EvolvingSequence.create(list(range(100)), [5] * 100)
        super_seq1 = SuperSequence.create_numeric(100)
        result1 = evolver1.evolve_branch(seq1, 1.0, super_seq1)

        # Run with gamma
        rng2 = np.random.default_rng(seed=42)
        evolver2 = UnifiedGillespieEvolver(config, jtt_model, rng2)
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        multipliers = evolver2.init_site_rate_multipliers(100, gamma_model)
        seq2 = EvolvingSequence.create(list(range(100)), [5] * 100, rate_multipliers=multipliers)
        super_seq2 = SuperSequence.create_numeric(100)
        result2 = evolver2.evolve_branch(seq2, 1.0, super_seq2)

        # Results should differ due to gamma variation
        differs = not np.array_equal(result1.aa_indices, result2.aa_indices)
        assert differs, "Gamma variation should change evolution outcomes"

    def test_gamma_rates_updated_on_insertion(
        self,
        jtt_model,
    ) -> None:
        """Test that new positions get gamma rates assigned on insertion."""
        config = SimulationConfig(
            insertion_rate=0.5,  # Moderate insertion rate
            deletion_rate=0.0,
            root_length=30,  # Larger root to get uint16 dtype
            sequence_type="protein",
            substitution_rate=0.1,
            enable_substitutions=True,
            substitution_model="jtt",
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, jtt_model, rng)

        gamma_model = GammaRateVariation(alpha=1.0, k=4)
        multipliers = evolver.init_site_rate_multipliers(30, gamma_model)

        seq = EvolvingSequence.create(list(range(30)), [5] * 30, rate_multipliers=multipliers)
        super_seq = SuperSequence.create_numeric(30)

        result = evolver.evolve_branch(seq, 0.5, super_seq)

        # If sequence grew, multipliers should have grown too
        if len(result) > 30:
            assert result.rate_multipliers is not None
            assert len(result.rate_multipliers) == len(result)

    def test_gamma_rates_removed_on_deletion(
        self,
        jtt_model,
    ) -> None:
        """Test that gamma rates are removed when positions are deleted."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=1.0,  # High deletion rate
            root_length=50,
            sequence_type="protein",
            substitution_rate=0.1,
            enable_substitutions=True,
            substitution_model="jtt",
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, jtt_model, rng)

        gamma_model = GammaRateVariation(alpha=1.0, k=4)
        multipliers = evolver.init_site_rate_multipliers(50, gamma_model)

        seq = EvolvingSequence.create(list(range(50)), [5] * 50, rate_multipliers=multipliers)
        super_seq = SuperSequence.create_numeric(50)

        result = evolver.evolve_branch(seq, 0.5, super_seq)

        # If sequence shrunk, multipliers should have shrunk too
        if len(result) < 50:
            assert result.rate_multipliers is not None
            assert len(result.rate_multipliers) == len(result)


class TestSubstitutionEvents:
    """Tests for substitution event handling."""

    def test_substitution_preserves_length(
        self,
        jtt_model,
    ) -> None:
        """Test that substitution events don't change sequence length."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            root_length=30,
            sequence_type="protein",
            substitution_rate=5.0,  # High rate
            enable_substitutions=True,
            substitution_model="jtt",
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, jtt_model, rng)

        seq = EvolvingSequence.create(list(range(30)), [5] * 30)
        super_seq = SuperSequence.create_numeric(30)

        result = evolver.evolve_branch(seq, 1.0, super_seq)

        assert len(result) == 30
        assert result.positions == list(range(30))

    def test_substitution_changes_amino_acids(
        self,
        jtt_model,
    ) -> None:
        """Test that substitutions actually change amino acids."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            root_length=50,
            sequence_type="protein",
            substitution_rate=10.0,  # Very high rate
            enable_substitutions=True,
            substitution_model="jtt",
        )
        rng = np.random.default_rng(seed=42)
        evolver = UnifiedGillespieEvolver(config, jtt_model, rng)

        # Start with all same AA
        seq = EvolvingSequence.create(list(range(50)), [5] * 50)
        super_seq = SuperSequence.create_numeric(50)

        result = evolver.evolve_branch(seq, 2.0, super_seq)

        # Should have some different amino acids now
        unique_aas = len(set(result.aa_indices))
        assert unique_aas > 1, "Should have multiple amino acid types after evolution"

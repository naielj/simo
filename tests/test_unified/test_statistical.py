# ABOUTME: Statistical differential tests for unified vs 3-phase simulation.
# ABOUTME: Uses KS tests to screen for large distributional differences.

"""Statistical validation tests for unified Gillespie evolution.

These tests run many simulations and compare distributions between
unified and 3-phase modes. Passing means the test did not detect a large
difference at this sample size; it is not a formal equivalence proof.

Tests are marked with @pytest.mark.statistical and are slow (1000+ simulations).
Run with: pytest -m statistical -v
"""

import numpy as np
import pytest
from scipy import stats
from collections import Counter
from typing import Dict, List, Tuple

from simo.config import SimulationConfig
from simo.simulator import Simulator


# Minimum p-value for this differential smoke to flag a distribution difference.
MIN_DIFFERENTIAL_PVALUE = 0.01  # Conservative threshold for 100 simulations

# Number of simulations for comparison
N_SIMS = 100  # Use fewer for faster tests, increase for more confidence


def count_gaps(sequence: str) -> int:
    """Count gaps in a sequence."""
    return sequence.count("-")


def ungapped_length(sequence: str) -> int:
    """Get length of sequence excluding gaps."""
    return len(sequence) - count_gaps(sequence)


def count_gap_blocks(sequence: str) -> int:
    """Count contiguous blocks of gaps."""
    blocks = 0
    in_gap = False
    for char in sequence:
        if char == "-":
            if not in_gap:
                blocks += 1
                in_gap = True
        else:
            in_gap = False
    return blocks


def run_simulations(
    config: SimulationConfig, n_sims: int
) -> List[Dict]:
    """Run multiple simulations and return list of MSA dicts."""
    sim = Simulator(config)
    msa_list = sim.run_simulations(n_sims)
    return [dict(msa.alignments) for msa in msa_list]


def extract_stats(msas: List[Dict]) -> Dict[str, np.ndarray]:
    """Extract statistics from a list of MSAs."""
    ungapped_lengths = []
    gap_counts = []
    gap_blocks = []
    alignment_lengths = []

    for msa in msas:
        for name, seq in msa.items():
            ungapped_lengths.append(ungapped_length(seq))
            gap_counts.append(count_gaps(seq))
            gap_blocks.append(count_gap_blocks(seq))
        # All sequences in an MSA have the same length
        if msa:
            alignment_lengths.append(len(next(iter(msa.values()))))

    return {
        "ungapped_lengths": np.array(ungapped_lengths),
        "gap_counts": np.array(gap_counts),
        "gap_blocks": np.array(gap_blocks),
        "alignment_lengths": np.array(alignment_lengths),
    }


def ks_compare(
    arr1: np.ndarray, arr2: np.ndarray, name: str
) -> Tuple[float, float]:
    """Run KS test and return statistic and p-value."""
    if len(arr1) == 0 or len(arr2) == 0:
        return 0.0, 1.0
    stat, pval = stats.ks_2samp(arr1, arr2)
    return stat, pval


AMINO_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")


def aa_frequency_vector(msa: Dict) -> np.ndarray:
    """Compute 20-element AA frequency vector from a single MSA.

    Counts only standard amino acid characters, ignoring gaps and
    placeholder characters. Returns frequencies in sorted AA order.
    """
    counts = Counter()
    total = 0
    for seq in msa.values():
        for ch in seq:
            if ch in AMINO_ALPHABET:
                counts[ch] += 1
                total += 1
    if total == 0:
        return np.zeros(20)
    sorted_aa = sorted(AMINO_ALPHABET)
    return np.array([counts[aa] / total for aa in sorted_aa])


def column_diversity(msa: Dict) -> float:
    """Mean number of distinct AAs per column (excluding gaps).

    For each alignment column, count the number of distinct standard
    amino acids present. Return the mean across all columns.
    """
    sequences = list(msa.values())
    if not sequences:
        return 0.0
    n_cols = len(sequences[0])
    if n_cols == 0:
        return 0.0
    diversities = []
    for j in range(n_cols):
        unique_aa = {seq[j] for seq in sequences if seq[j] in AMINO_ALPHABET}
        if unique_aa:
            diversities.append(len(unique_aa))
    if not diversities:
        return 0.0
    return float(np.mean(diversities))


def extract_substitution_stats(
    msas: List[Dict],
) -> Dict[str, np.ndarray]:
    """Extract substitution-level statistics from a list of MSAs.

    Returns per-MSA AA frequency vectors (stacked) and per-MSA mean
    column diversity.
    """
    freq_vectors = []
    diversities = []
    for msa in msas:
        freq_vectors.append(aa_frequency_vector(msa))
        diversities.append(column_diversity(msa))
    return {
        "aa_freq_vectors": np.array(freq_vectors),
        "mean_diversity": np.array(diversities),
    }


@pytest.mark.statistical
class TestStatisticalEquivalence:
    """KS smoke tests comparing unified vs 3-phase distributions."""

    @pytest.fixture
    def base_config_params(self) -> Dict:
        """Base parameters for comparison tests."""
        return {
            "insertion_rate": 0.1,
            "deletion_rate": 0.1,
            "zipf_alpha": 1.7,
            "truncation": 10,
            "root_length": 50,
            "tree": "((A:0.2,B:0.2):0.1,C:0.3);",
            "sequence_type": "protein",
            "substitution_rate": 1.0,
            "enable_substitutions": True,
            "substitution_model": "jtt",
            "random_seed": 42,
        }

    def test_sequence_length_distribution(self, base_config_params: Dict) -> None:
        """Compare ungapped sequence length distributions."""
        # Run 3-phase simulations
        config_3phase = SimulationConfig(
            **base_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        # Run unified simulations
        config_unified = SimulationConfig(
            **base_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        # Compare ungapped lengths
        stat, pval = ks_compare(
            stats_3phase["ungapped_lengths"],
            stats_unified["ungapped_lengths"],
            "ungapped_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Ungapped length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_gap_count_distribution(self, base_config_params: Dict) -> None:
        """Compare gap count distributions."""
        config_3phase = SimulationConfig(
            **base_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **base_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["gap_counts"],
            stats_unified["gap_counts"],
            "gap_counts",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Gap count distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_alignment_length_distribution(self, base_config_params: Dict) -> None:
        """Compare alignment length distributions."""
        config_3phase = SimulationConfig(
            **base_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **base_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["alignment_lengths"],
            stats_unified["alignment_lengths"],
            "alignment_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Alignment length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_gap_block_distribution(self, base_config_params: Dict) -> None:
        """Compare gap block count distributions."""
        config_3phase = SimulationConfig(
            **base_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **base_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["gap_blocks"],
            stats_unified["gap_blocks"],
            "gap_blocks",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Gap block distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )


@pytest.mark.statistical
class TestIndelOnlyStatistics:
    """Statistical tests for indel-only mode."""

    @pytest.fixture
    def indel_config_params(self) -> Dict:
        """Parameters for indel-only comparison."""
        return {
            "insertion_rate": 0.2,
            "deletion_rate": 0.2,
            "zipf_alpha": 1.7,
            "truncation": 15,
            "root_length": 100,
            "tree": "((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2);",
            "sequence_type": "string",
            "enable_substitutions": False,
            "random_seed": 123,
        }

    def test_indel_only_length_distribution(self, indel_config_params: Dict) -> None:
        """Compare sequence length distributions in indel-only mode."""
        config_3phase = SimulationConfig(
            **indel_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **indel_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["ungapped_lengths"],
            stats_unified["ungapped_lengths"],
            "ungapped_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Indel-only length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_indel_only_gap_distribution(self, indel_config_params: Dict) -> None:
        """Compare gap distributions in indel-only mode."""
        config_3phase = SimulationConfig(
            **indel_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **indel_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["gap_counts"],
            stats_unified["gap_counts"],
            "gap_counts",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Indel-only gap distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )


@pytest.mark.statistical
class TestDNAModeStatistics:
    """Statistical tests for DNA mode."""

    @pytest.fixture
    def dna_config_params(self) -> Dict:
        """Parameters for DNA mode comparison."""
        return {
            "insertion_rate": 0.1,
            "deletion_rate": 0.1,
            "zipf_alpha": 1.7,
            "truncation": 10,
            "root_length": 80,
            "tree": "(A:0.15,B:0.15);",
            "sequence_type": "dna",
            "substitution_rate": 1.0,
            "enable_substitutions": True,
            "substitution_model": "jc",
            "random_seed": 456,
        }

    def test_dna_length_distribution(self, dna_config_params: Dict) -> None:
        """Compare sequence length distributions in DNA mode."""
        config_3phase = SimulationConfig(
            **dna_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **dna_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["ungapped_lengths"],
            stats_unified["ungapped_lengths"],
            "ungapped_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"DNA length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )


@pytest.mark.statistical
class TestLongBranchStatistics:
    """Statistical tests with longer branch lengths."""

    @pytest.fixture
    def long_branch_params(self) -> Dict:
        """Parameters with longer branches for more evolution."""
        return {
            "insertion_rate": 0.15,
            "deletion_rate": 0.15,
            "zipf_alpha": 1.7,
            "truncation": 20,
            "root_length": 100,
            "tree": "((A:0.5,B:0.5):0.3,C:0.8);",
            "sequence_type": "protein",
            "substitution_rate": 1.0,
            "enable_substitutions": True,
            "substitution_model": "jtt",
            "random_seed": 789,
        }

    def test_long_branch_length_distribution(self, long_branch_params: Dict) -> None:
        """Compare distributions with longer branches."""
        config_3phase = SimulationConfig(
            **long_branch_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **long_branch_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["ungapped_lengths"],
            stats_unified["ungapped_lengths"],
            "ungapped_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Long branch length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_long_branch_gap_distribution(self, long_branch_params: Dict) -> None:
        """Compare gap distributions with longer branches."""
        config_3phase = SimulationConfig(
            **long_branch_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **long_branch_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["gap_counts"],
            stats_unified["gap_counts"],
            "gap_counts",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Long branch gap distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )


@pytest.mark.statistical
class TestCombinedSubstitutionMetrics:
    """Statistical tests for combined S/I/D with substitution-level metrics.

    Screens for large amino acid composition and column diversity differences
    when both indels and substitutions are active.
    """

    @pytest.fixture
    def combined_config_params(self) -> Dict:
        """Parameters with both indels and substitutions enabled."""
        return {
            "insertion_rate": 0.1,
            "deletion_rate": 0.1,
            "zipf_alpha": 1.7,
            "truncation": 10,
            "root_length": 100,
            "tree": "((A:0.3,B:0.3):0.15,C:0.45);",
            "sequence_type": "protein",
            "substitution_rate": 1.0,
            "enable_substitutions": True,
            "substitution_model": "jtt",
            "random_seed": 314,
        }

    def test_aa_frequency_distribution(self, combined_config_params: Dict) -> None:
        """Compare per-AA frequency distributions between modes.

        For each of the 20 amino acids, compare the distribution of
        per-MSA frequencies using a KS test.
        """
        config_3phase = SimulationConfig(
            **combined_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        sub_stats_3phase = extract_substitution_stats(msas_3phase)

        config_unified = SimulationConfig(
            **combined_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        sub_stats_unified = extract_substitution_stats(msas_unified)

        sorted_aa = sorted(AMINO_ALPHABET)
        for i, aa in enumerate(sorted_aa):
            freq_3phase = sub_stats_3phase["aa_freq_vectors"][:, i]
            freq_unified = sub_stats_unified["aa_freq_vectors"][:, i]
            stat, pval = ks_compare(freq_3phase, freq_unified, f"aa_freq_{aa}")
            assert pval > MIN_DIFFERENTIAL_PVALUE, (
                f"AA frequency for {aa} differs: KS stat={stat:.4f}, "
                f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
            )

    def test_column_diversity_distribution(
        self, combined_config_params: Dict
    ) -> None:
        """Compare mean column diversity distributions between modes."""
        config_3phase = SimulationConfig(
            **combined_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        sub_stats_3phase = extract_substitution_stats(msas_3phase)

        config_unified = SimulationConfig(
            **combined_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        sub_stats_unified = extract_substitution_stats(msas_unified)

        stat, pval = ks_compare(
            sub_stats_3phase["mean_diversity"],
            sub_stats_unified["mean_diversity"],
            "mean_diversity",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Column diversity distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )


@pytest.mark.statistical
class TestRateVariationStatistics:
    """Statistical tests with gamma-distributed site rate variation.

    Screens for large distributional differences when substitution rates vary
    across sites according to a discretized gamma distribution.
    """

    @pytest.fixture
    def rate_var_config_params(self) -> Dict:
        """Parameters with gamma rate variation enabled."""
        return {
            "insertion_rate": 0.08,
            "deletion_rate": 0.08,
            "zipf_alpha": 1.7,
            "truncation": 10,
            "root_length": 100,
            "tree": "((A:0.25,B:0.25):0.1,C:0.35);",
            "sequence_type": "protein",
            "substitution_rate": 1.0,
            "enable_substitutions": True,
            "substitution_model": "jtt",
            "enable_substitution_rate_variation": True,
            "gamma_alpha": 0.5,
            "gamma_categories": 4,
            "random_seed": 271,
        }

    def test_rate_variation_length_distribution(
        self, rate_var_config_params: Dict
    ) -> None:
        """Compare sequence length distributions with rate variation."""
        config_3phase = SimulationConfig(
            **rate_var_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        stats_3phase = extract_stats(msas_3phase)

        config_unified = SimulationConfig(
            **rate_var_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        stats_unified = extract_stats(msas_unified)

        stat, pval = ks_compare(
            stats_3phase["ungapped_lengths"],
            stats_unified["ungapped_lengths"],
            "ungapped_lengths",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Rate variation length distributions differ: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

    def test_rate_variation_aa_frequency(
        self, rate_var_config_params: Dict
    ) -> None:
        """Compare AA frequency distributions with rate variation.

        Gamma rate variation changes the substitution landscape --
        some sites evolve fast (more diverse), others stay conserved.
        The aggregate AA frequencies should still match.
        """
        config_3phase = SimulationConfig(
            **rate_var_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        sub_stats_3phase = extract_substitution_stats(msas_3phase)

        config_unified = SimulationConfig(
            **rate_var_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        sub_stats_unified = extract_substitution_stats(msas_unified)

        sorted_aa = sorted(AMINO_ALPHABET)
        for i, aa in enumerate(sorted_aa):
            freq_3phase = sub_stats_3phase["aa_freq_vectors"][:, i]
            freq_unified = sub_stats_unified["aa_freq_vectors"][:, i]
            stat, pval = ks_compare(freq_3phase, freq_unified, f"rate_var_aa_{aa}")
            assert pval > MIN_DIFFERENTIAL_PVALUE, (
                f"Rate variation AA freq for {aa} differs: "
                f"KS stat={stat:.4f}, p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
            )

    def test_rate_variation_column_diversity_distribution(
        self, rate_var_config_params: Dict
    ) -> None:
        """Compare mean column diversity distributions with rate variation."""
        config_3phase = SimulationConfig(
            **rate_var_config_params, evolution_mode="three_phase"
        )
        msas_3phase = run_simulations(config_3phase, N_SIMS)
        sub_stats_3phase = extract_substitution_stats(msas_3phase)

        config_unified = SimulationConfig(
            **rate_var_config_params, evolution_mode="unified"
        )
        msas_unified = run_simulations(config_unified, N_SIMS)
        sub_stats_unified = extract_substitution_stats(msas_unified)

        stat, pval = ks_compare(
            sub_stats_3phase["mean_diversity"],
            sub_stats_unified["mean_diversity"],
            "rate_var_mean_diversity",
        )
        assert pval > MIN_DIFFERENTIAL_PVALUE, (
            f"Rate variation column diversity differs: KS stat={stat:.4f}, "
            f"p={pval:.4f} < {MIN_DIFFERENTIAL_PVALUE}"
        )

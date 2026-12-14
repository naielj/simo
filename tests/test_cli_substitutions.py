"""Tests for CLI substitution-related arguments and integration.

Uses click's CliRunner for testing.
"""

import pytest
from click.testing import CliRunner

from simo.cli import cli


class TestSubstitutionArguments:
    """Test substitution-related CLI arguments"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_substitution_options_in_help(self, runner):
        """Test substitution-related options appear in help"""
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        assert '--sequence-type' in result.output
        assert '--substitution-model' in result.output
        assert '--substitution-algorithm' in result.output
        assert '--enable-substitutions' in result.output

    def test_substitution_custom_args(self, runner):
        """Test custom substitution arguments"""
        result = runner.invoke(cli, ['run',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--substitution-rate', '2.5',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0

    def test_invalid_sequence_type(self, runner):
        """Test invalid sequence type"""
        result = runner.invoke(cli, ['run', '--sequence-type', 'invalid'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_substitution_rate_without_enable_rejected(self, runner):
        """--substitution-rate without --enable-substitutions is rejected."""
        result = runner.invoke(cli, ['run',
            '--substitution-rate', '2.5',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert '--substitution-rate requires --enable-substitutions' in result.output

    def test_substitution_model_without_enable_rejected(self, runner):
        """--substitution-model without --enable-substitutions is rejected."""
        result = runner.invoke(cli, ['run',
            '--substitution-model', 'lg',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert '--substitution-model requires --enable-substitutions' in result.output

    def test_substitution_algorithm_without_enable_rejected(self, runner):
        """--substitution-algorithm without --enable-substitutions is rejected."""
        result = runner.invoke(cli, ['run',
            '--substitution-algorithm', 'gillespie',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert '--substitution-algorithm requires --enable-substitutions' in result.output

    def test_substitution_rate_with_enable_passes(self, runner):
        """--substitution-rate with --enable-substitutions succeeds."""
        result = runner.invoke(cli, ['run',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--substitution-rate', '2.5',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0

    def test_preset_satisfies_prerequisite_for_cli_flag(self, runner, tmp_path):
        """A preset providing enable_substitutions satisfies prerequisite for CLI --substitution-rate."""
        result = runner.invoke(cli, ['run',
            '--preset', 'subs-matrix',
            '--substitution-rate', '2.5',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0


class TestSubstitutionIntegration:
    """Test full CLI integration with substitutions"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_cli_integration_with_substitutions(self, runner, tmp_path):
        """Test full CLI integration with substitutions"""
        result = runner.invoke(cli, ['run',
            '--root', '20',
            '--tree', '(A:0.1,B:0.1);',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--substitution-rate', '1.0',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0

        fasta_file = tmp_path / "msa_0.fasta"
        assert fasta_file.exists()
        content = fasta_file.read_text()

        # Should contain amino acids
        assert any(aa in content for aa in 'ARNDCQEGHILKMFPSTWYV')

    def test_dna_substitution_with_jc_model(self, runner, tmp_path):
        """Test DNA substitution with JC model"""
        result = runner.invoke(cli, ['run',
            '--root', '20',
            '--tree', '(A:0.1,B:0.1);',
            '--sequence-type', 'dna',
            '--enable-substitutions',
            '--substitution-model', 'jc',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0

        fasta_file = tmp_path / "msa_0.fasta"
        assert fasta_file.exists()
        content = fasta_file.read_text()

        # Should contain nucleotides
        assert any(nt in content for nt in 'ACGT')

    def test_substitution_model_mismatch_rejected(self, runner):
        """Test that protein model with DNA sequence type is rejected"""
        result = runner.invoke(cli, ['run',
            '--sequence-type', 'dna',
            '--enable-substitutions',
            '--substitution-model', 'jtt',  # Protein model
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code != 0
        assert 'protein' in result.output.lower()

    def test_gillespie_algorithm(self, runner, tmp_path):
        """Test Gillespie substitution algorithm"""
        result = runner.invoke(cli, ['run',
            '--root', '20',
            '--tree', '(A:0.1,B:0.1);',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--substitution-algorithm', 'gillespie',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        fasta_file = tmp_path / "msa_0.fasta"
        assert fasta_file.exists()


class TestRateVariation:
    """Test rate variation CLI arguments"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_rate_variation_with_substitutions(self, runner, tmp_path):
        """Test rate variation enabled with substitutions"""
        result = runner.invoke(cli, ['run',
            '--root', '20',
            '--tree', '(A:0.1,B:0.1);',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--enable-substitution-rate-variation',
            '--gamma-alpha', '0.5',
            '--gamma-categories', '4',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0

    def test_rate_variation_without_substitutions_rejected(self, runner):
        """Test rate variation without substitutions is rejected"""
        result = runner.invoke(cli, ['run',
            '--enable-substitution-rate-variation',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code != 0
        assert 'requires --enable-substitutions' in result.output

    def test_gamma_alpha_without_enabling_flags_rejected(self, runner):
        """--gamma-alpha without both enabling flags is rejected."""
        result = runner.invoke(cli, ['run',
            '--gamma-alpha', '1.0',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert '--gamma-alpha requires' in result.output

    def test_gamma_categories_without_enabling_flags_rejected(self, runner):
        """--gamma-categories without both enabling flags is rejected."""
        result = runner.invoke(cli, ['run',
            '--gamma-categories', '8',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert '--gamma-categories requires' in result.output

    def test_gamma_alpha_with_rate_variation_but_no_substitutions_rejected(self, runner):
        """--gamma-alpha with --enable-substitution-rate-variation but no --enable-substitutions is rejected."""
        result = runner.invoke(cli, ['run',
            '--enable-substitution-rate-variation',
            '--gamma-alpha', '1.0',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code != 0
        assert 'requires --enable-substitutions' in result.output

    def test_gamma_with_both_flags_passes(self, runner, tmp_path):
        """--gamma-alpha and --gamma-categories with both enabling flags succeeds."""
        result = runner.invoke(cli, ['run',
            '--root', '20',
            '--tree', '(A:0.1,B:0.1);',
            '--sequence-type', 'protein',
            '--enable-substitutions',
            '--enable-substitution-rate-variation',
            '--gamma-alpha', '1.0',
            '--gamma-categories', '8',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0

    def test_gamma_alpha_range(self, runner):
        """Test gamma-alpha parameter range validation"""
        # Too low
        result = runner.invoke(cli, ['run', '--gamma-alpha', '0.001'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

        # Too high
        result = runner.invoke(cli, ['run', '--gamma-alpha', '200'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_gamma_categories_range(self, runner):
        """Test gamma-categories parameter range validation"""
        # Too low
        result = runner.invoke(cli, ['run', '--gamma-categories', '0'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

        # Too high
        result = runner.invoke(cli, ['run', '--gamma-categories', '50'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

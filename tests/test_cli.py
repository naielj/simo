"""Comprehensive test suite for cli.py.

Tests for command-line argument parsing and I/O operations using click's CliRunner.
"""

import pytest
from unittest.mock import MagicMock

from click.testing import CliRunner

from simo.cli import cli, run_simulations_and_save, build_config
from simo.alignment_io import write_msa
from simo.io_mode import OutputMode
from simo.msa import MSA


class TestArgumentParsing:
    """Test command-line argument parsing with click"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_run_help_lists_options(self, runner):
        """Test that help output lists key CLI options."""
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        # Verify key options appear in help, without pinning exact default values
        assert '--root' in result.output
        assert '--tree' in result.output
        assert '--insertion-rate' in result.output
        assert '--zipfalpha' in result.output

    def test_parse_args_custom_values(self, runner, tmp_path):
        """Test parsing with custom argument values"""
        result = runner.invoke(cli, [
            'run',
            '--root', '200',
            '--tree', '(A:0.3,B:0.7);',
            '--insertion-rate', '0.2',
            '--deletion-rate', '0.15',
            '--zipfalpha', '2.0',
            '--truncate', '100',
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])
        # Should run successfully with valid args
        assert result.exit_code == 0

    def test_parse_args_invalid_loglevel(self, runner):
        """Test parsing with invalid log level"""
        result = runner.invoke(cli, ['run', '--loglevel', 'INVALID'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_parse_args_help(self, runner):
        """Test help argument"""
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        assert 'Run sequence evolution simulation' in result.output


class TestClickValidation:
    """Test click-based argument validation"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_numsims_zero_rejected(self, runner):
        """Test that --numsims=0 is rejected by click's IntRange"""
        result = runner.invoke(cli, ['run', '--numsims', '0'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_numsims_negative_rejected(self, runner):
        """Test that --numsims=-1 is rejected by click's IntRange"""
        result = runner.invoke(cli, ['run', '--numsims', '-1'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_numsims_positive_accepted(self, runner):
        """Test that --numsims=1 is accepted"""
        result = runner.invoke(cli, ['run', '--numsims', '1', '--seed', '42', '--loglevel', 'WARNING'])
        assert result.exit_code == 0

    def test_root_out_of_range_rejected(self, runner):
        """Test that root outside valid range is rejected"""
        result = runner.invoke(cli, ['run', '--root', '-5'])
        assert result.exit_code != 0
        assert 'Invalid value' in result.output

    def test_zipfalpha_out_of_range_rejected(self, runner):
        """Test that zipfalpha outside valid range is rejected"""
        result = runner.invoke(cli, ['run', '--zipfalpha', '0.5'])  # Below 1.01 minimum
        assert result.exit_code != 0
        assert 'Invalid value' in result.output


class TestCrossOptionValidation:
    """Test cross-option validation via callbacks"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_substitution_model_sequence_type_mismatch(self, runner):
        """Test that protein model with non-protein sequence type is rejected"""
        result = runner.invoke(cli, [
            'run',
            '--enable-substitutions',
            '--sequence-type', 'string',
            '--substitution-model', 'jtt',
        ])
        assert result.exit_code != 0
        assert 'requires --sequence-type protein' in result.output

    def test_rate_variation_without_substitutions(self, runner):
        """Test that rate variation without substitutions is rejected"""
        result = runner.invoke(cli, [
            'run',
            '--enable-substitution-rate-variation',
        ])
        assert result.exit_code != 0
        assert 'requires --enable-substitutions' in result.output


class TestAlignmentIO:
    """Test unified alignment I/O facade"""

    def test_write_msa_split_mode_success(self, tmp_path):
        """Test successful MSA writing in SPLIT mode"""
        msa = MSA({'A': ['A', 'T', 'G'], 'B': ['A', '-', 'G']})

        write_msa(msa, tmp_path, 0, OutputMode.SPLIT)

        output_file = tmp_path / "msa_0.fasta"
        assert output_file.exists()

        content = output_file.read_text()
        assert '>A' in content
        assert '>B' in content
        assert 'ATG' in content
        assert 'A-G' in content

    def test_write_msa_different_index(self, tmp_path):
        """Test writing MSA with different simulation index"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})

        write_msa(msa, tmp_path, 5, OutputMode.SPLIT)

        output_file = tmp_path / "msa_5.fasta"
        assert output_file.exists()

    def test_write_msa_creates_directory(self, tmp_path):
        """Test that MSA writing creates directories automatically"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})
        output_path = tmp_path / "subdir"

        write_msa(msa, output_path, 0, OutputMode.SPLIT)

        output_file = output_path / "msa_0.fasta"
        assert output_file.exists()

    def test_write_msa_none_mode(self, tmp_path):
        """Test NONE mode doesn't write files"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})

        write_msa(msa, tmp_path, 0, OutputMode.NONE)

        output_file = tmp_path / "msa_0.fasta"
        assert not output_file.exists()

    def test_output_filename_rejects_path_traversal(self, tmp_path):
        """Test that path traversal in output_filename is rejected"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})

        with pytest.raises(ValueError, match="path"):
            write_msa(msa, tmp_path, 0, OutputMode.AGGREGATE, output_filename="../escape.fasta")

    def test_output_filename_rejects_absolute_path(self, tmp_path):
        """Test that absolute paths in output_filename are rejected"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})

        with pytest.raises(ValueError, match="path"):
            write_msa(msa, tmp_path, 0, OutputMode.AGGREGATE, output_filename="/tmp/escape.fasta")

    def test_output_filename_rejects_path_separators(self, tmp_path):
        """Test that path separators in output_filename are rejected"""
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})

        with pytest.raises(ValueError, match="path"):
            write_msa(msa, tmp_path, 0, OutputMode.AGGREGATE, output_filename="sub/escape.fasta")


class TestRunSimulationsAndSave:
    """Test run_simulations_and_save function"""

    @pytest.fixture
    def mock_simulator(self):
        """Create a mock simulator"""
        simulator = MagicMock()
        msa = MSA({'A': ['A', 'T'], 'B': ['A', 'T']})
        simulator.run_simulation.return_value = msa
        return simulator

    def test_run_single_simulation_no_output(self, mock_simulator):
        """Test running single simulation without output"""
        result = run_simulations_and_save(mock_simulator, 1, None)

        assert len(result) == 1
        assert isinstance(result[0], MSA)
        mock_simulator.run_simulation.assert_called_once()

    def test_run_single_simulation_with_output(self, mock_simulator, tmp_path):
        """Test running single simulation with output"""
        output_path = str(tmp_path)

        result = run_simulations_and_save(mock_simulator, 1, output_path)

        assert len(result) == 0  # Memory efficient mode
        mock_simulator.run_simulation.assert_called_once()

        output_file = tmp_path / "msa_0.fasta"
        assert output_file.exists()

        # Test explicit return_results=True
        mock_simulator.reset_mock()
        result_with_msas = run_simulations_and_save(mock_simulator, 1, output_path, return_results=True)

        assert len(result_with_msas) == 1
        assert isinstance(result_with_msas[0], MSA)

    def test_run_multiple_simulations_no_output(self, mock_simulator):
        """Test running multiple simulations without output"""
        result = run_simulations_and_save(mock_simulator, 3, None)

        assert len(result) == 3
        assert all(isinstance(msa, MSA) for msa in result)
        assert mock_simulator.run_simulation.call_count == 3

    def test_run_multiple_simulations_with_output(self, mock_simulator, tmp_path):
        """Test running multiple simulations with output"""
        output_path = str(tmp_path)

        result = run_simulations_and_save(mock_simulator, 3, output_path)

        assert len(result) == 0  # Memory efficient mode
        assert mock_simulator.run_simulation.call_count == 3

        for i in range(3):
            output_file = tmp_path / f"msa_{i}.fasta"
            assert output_file.exists()

    @pytest.mark.parametrize("n_sims", [0, -1, -100])
    def test_run_simulations_rejects_invalid_n_sims(self, mock_simulator, n_sims):
        """Test that n_sims < 1 raises ValueError"""
        with pytest.raises(ValueError, match="n_sims must be a positive integer"):
            run_simulations_and_save(mock_simulator, n_sims, None)

    def test_run_simulations_exception_handling(self, mock_simulator):
        """Test exception handling in run_simulations_and_save"""
        mock_simulator.run_simulation.side_effect = Exception("Test error")

        with pytest.raises(Exception, match="Test error"):
            run_simulations_and_save(mock_simulator, 1, None)


class TestBuildConfig:
    """Test build_config function"""

    def test_build_config_from_params(self):
        """Test that params dict is properly converted to SimulationConfig"""
        params = {
            'root': 150,
            'tree': '(A:0.2,B:0.8);',
            'insertion_rate': 0.25,
            'deletion_rate': 0.35,
            'zipfalpha': 1.9,
            'truncate': 75,
            'seed': 123,
            'numsims': 1,
            'sequence_type': 'string',
            'enable_substitutions': False,
            'substitution_rate': 1.0,
            'substitution_model': 'jtt',
            'substitution_algorithm': 'matrix',
            'save_root': False,
            'unalign': False,
            'enable_substitution_rate_variation': False,
            'gamma_alpha': 0.5,
            'gamma_categories': 4,
        }

        config = build_config(params)

        assert config.root_length == 150
        assert config.tree == '(A:0.2,B:0.8);'
        assert config.insertion_rate == 0.25
        assert config.deletion_rate == 0.35
        assert config.zipf_alpha == 1.9
        assert config.truncation == 75
        assert config.random_seed == 123


class TestMainFunction:
    """Test main function integration"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_main_with_minimal_args(self, runner, tmp_path):
        """Test main function with minimal arguments"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B:0.1);',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        output_file = tmp_path / "msa_0.fasta"
        assert output_file.exists()

    def test_main_without_output_path(self, runner):
        """Test main function without output path"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B:0.1);',
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0

    def test_main_with_multiple_simulations(self, runner, tmp_path):
        """Test main function with multiple simulations"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B:0.1);',
            '--outputpath', str(tmp_path),
            '--numsims', '3',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        for i in range(3):
            output_file = tmp_path / f"msa_{i}.fasta"
            assert output_file.exists()

    def test_main_with_tree_file(self, runner, tmp_path):
        """Test main function with tree from file"""
        tree_file = tmp_path / "test_tree.txt"
        tree_file.write_text("(A:0.1,B:0.1);")
        output_dir = tmp_path / "output"

        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', str(tree_file),
            '--outputpath', str(output_dir),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        output_file = output_dir / "msa_0.fasta"
        assert output_file.exists()

    def test_main_with_invalid_config(self, runner):
        """Test main function with invalid configuration"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B#0.2)',
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code != 0

    def test_main_with_custom_rates(self, runner, tmp_path):
        """Test main function with custom indel rates"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B:0.1);',
            '--insertion-rate', '0.2',
            '--deletion-rate', '0.3',
            '--zipfalpha', '2.0',
            '--truncate', '20',
            '--outputpath', str(tmp_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        output_file = tmp_path / "msa_0.fasta"
        assert output_file.exists()


class TestLoggingConfiguration:
    """Test logging configuration"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_log_levels_accepted(self, runner):
        """Test that all log levels are accepted"""
        for level in ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']:
            result = runner.invoke(cli, ['run',
                '--loglevel', level,
                '--seed', '42',
                '--numsims', '1',
            ])
            assert result.exit_code == 0, f"Failed for level {level}: {result.output}"

    def test_log_levels_case_insensitive(self, runner):
        """Test that log levels are case insensitive"""
        result = runner.invoke(cli, ['run',
            '--loglevel', 'warning',
            '--seed', '42',
            '--numsims', '1',
        ])
        assert result.exit_code == 0


class TestFileHandling:
    """Test file handling edge cases"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_output_path_creation(self, runner, tmp_path):
        """Test that output paths are created correctly"""
        base_path = tmp_path / "nested" / "path"

        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '(A:0.1,B:0.1);',
            '--outputpath', str(base_path),
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code == 0
        assert base_path.exists()
        output_file = base_path / "msa_0.fasta"
        assert output_file.exists()

    def test_nonexistent_tree_file(self, runner):
        """Test handling of nonexistent tree file"""
        result = runner.invoke(cli, ['run',
            '--root', '10',
            '--tree', '/nonexistent/tree/file.txt',
            '--numsims', '1',
            '--seed', '42',
            '--loglevel', 'WARNING',
        ])

        assert result.exit_code != 0


class TestCLIGroup:
    """Test CLI group structure and help"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_group_help(self, runner):
        """Test that group shows help with available commands"""
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
        assert 'SIMO - Phylogenetic Sequence Evolution Simulator' in result.output
        assert 'run' in result.output
        assert 'demo' in result.output
        assert 'presets' in result.output

    def test_group_no_args_shows_help(self, runner):
        """Test that invoking cli without args shows help"""
        result = runner.invoke(cli, [])
        assert result.exit_code == 0
        assert 'run' in result.output
        assert 'demo' in result.output

    def test_run_subcommand_help(self, runner):
        """Test run subcommand help"""
        result = runner.invoke(cli, ['run', '--help'])
        assert result.exit_code == 0
        assert 'Run sequence evolution simulation' in result.output
        assert '--tree' in result.output
        assert '--root' in result.output
        assert '--preset' in result.output

    def test_demo_subcommand_help(self, runner):
        """Test demo subcommand help"""
        result = runner.invoke(cli, ['demo', '--help'])
        assert result.exit_code == 0
        assert 'demonstration' in result.output.lower()
        assert '--output' in result.output
        assert '--quiet' in result.output

    def test_presets_subcommand_help(self, runner):
        """Test presets subcommand help"""
        result = runner.invoke(cli, ['presets', '--help'])
        assert result.exit_code == 0
        assert 'preset' in result.output.lower()


class TestDemoCommand:
    """Test demo subcommand"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_demo_runs_successfully(self, runner):
        """Test that demo runs without error"""
        result = runner.invoke(cli, ['demo'])
        assert result.exit_code == 0
        # Should output FASTA format
        assert '>' in result.output

    def test_demo_quiet_mode(self, runner):
        """Test demo quiet mode suppresses intro text"""
        result = runner.invoke(cli, ['demo', '-q'])
        assert result.exit_code == 0
        # Should start directly with FASTA
        assert result.output.startswith('>')
        # Should not contain intro text
        assert 'SIMO Demo' not in result.output

    def test_demo_output_to_file(self, runner, tmp_path):
        """Test demo writes to file when -o specified"""
        output_file = tmp_path / "demo_output.fasta"
        result = runner.invoke(cli, ['demo', '-o', str(output_file)])
        assert result.exit_code == 0
        assert output_file.exists()
        content = output_file.read_text()
        assert '>' in content

    def test_demo_output_quiet(self, runner, tmp_path):
        """Test demo with output and quiet flags"""
        output_file = tmp_path / "demo_output.fasta"
        result = runner.invoke(cli, ['demo', '-o', str(output_file), '-q'])
        assert result.exit_code == 0
        # No stdout output in quiet mode with file output
        assert result.output.strip() == ''
        assert output_file.exists()

    def test_demo_produces_protein_sequences(self, runner):
        """Test that demo produces protein sequences"""
        result = runner.invoke(cli, ['demo', '-q'])
        assert result.exit_code == 0
        # Check for amino acids (not just A, C, G, T)
        lines = result.output.strip().split('\n')
        sequence_lines = [line for line in lines if not line.startswith('>')]
        all_chars = ''.join(sequence_lines)
        # Should contain at least some amino acids beyond nucleotides
        amino_acids = set('ARNDCQEGHILKMFPSTWYV')
        found_amino_acids = set(all_chars) & amino_acids
        assert len(found_amino_acids) > 4  # More variety than just ACGT

    def test_demo_has_expected_taxa(self, runner):
        """Test that demo produces expected taxa from mammalian tree"""
        result = runner.invoke(cli, ['demo', '-q'])
        assert result.exit_code == 0
        assert '>Human' in result.output
        assert '>Chimp' in result.output
        assert '>Mouse' in result.output
        assert '>Rat' in result.output


class TestPresetLoading:
    """Test preset loading functionality"""

    def test_list_presets(self):
        """Test that list_presets returns expected presets"""
        from simo.cli_presets import list_presets
        presets = list_presets()
        assert 'quick' in presets
        assert 'indels' in presets
        assert 'subs-matrix' in presets
        assert 'subs-gillespie' in presets
        assert 'dna' in presets
        assert 'large' in presets

    def test_load_preset_quick(self):
        """Test loading the quick preset"""
        from simo.cli_presets import load_preset
        preset = load_preset('quick')
        assert preset['numsims'] == 5
        assert preset['root'] == 100
        assert preset['tree'] == '(A:0.1,B:0.1);'
        assert preset['loglevel'] == 'WARNING'

    def test_load_preset_indels(self):
        """Test loading the indels preset"""
        from simo.cli_presets import load_preset
        preset = load_preset('indels')
        assert preset['numsims'] == 10
        assert preset['root'] == 1000
        assert preset['sequence_type'] == 'protein'
        assert 'enable_substitutions' not in preset

    def test_load_preset_subs_matrix(self):
        """Test loading the subs-matrix preset"""
        from simo.cli_presets import load_preset
        preset = load_preset('subs-matrix')
        assert preset['enable_substitutions'] is True
        assert preset['substitution_model'] == 'jtt'
        assert preset['substitution_algorithm'] == 'matrix'

    def test_load_preset_unknown_raises_error(self):
        """Test that loading an unknown preset raises PresetError"""
        from simo.cli_presets import load_preset, PresetError
        with pytest.raises(PresetError, match="Unknown preset"):
            load_preset('nonexistent-preset')

    def test_get_preset_description(self):
        """Test extracting preset descriptions"""
        from simo.cli_presets import get_preset_description
        desc = get_preset_description('quick')
        assert 'Fast' in desc or 'fast' in desc or 'test' in desc.lower()


class TestPresetCLIIntegration:
    """Test preset integration with CLI"""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_preset_quick_runs(self, runner, tmp_path):
        """Test running with the quick preset"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'quick',
            '--outputpath', str(tmp_path),
        ])
        assert result.exit_code == 0
        # Quick preset has 5 sims
        for i in range(5):
            assert (tmp_path / f"msa_{i}.fasta").exists()

    def test_preset_values_applied(self, runner, tmp_path):
        """Test that preset values are correctly applied"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'quick',
            '--outputpath', str(tmp_path),
        ])
        assert result.exit_code == 0
        # Quick preset creates 5 output files
        output_files = list(tmp_path.glob("msa_*.fasta"))
        assert len(output_files) == 5

    def test_cli_args_override_preset(self, runner, tmp_path):
        """Test that CLI args override preset values"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'quick',
            '--numsims', '2',
            '--outputpath', str(tmp_path),
        ])
        assert result.exit_code == 0
        # CLI arg --numsims 2 should override quick preset's 5
        output_files = list(tmp_path.glob("msa_*.fasta"))
        assert len(output_files) == 2

    def test_unknown_preset_error(self, runner):
        """Test that unknown preset gives a helpful error"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'nonexistent',
        ])
        assert result.exit_code != 0
        assert 'Unknown preset' in result.output or 'nonexistent' in result.output

    def test_presets_command_lists_presets(self, runner):
        """Test that 'simo presets' lists available presets"""
        result = runner.invoke(cli, ['presets'])
        assert result.exit_code == 0
        assert 'quick' in result.output
        assert 'indels' in result.output
        assert 'subs-matrix' in result.output

    def test_preset_subs_matrix_runs(self, runner, tmp_path):
        """Test running with the subs-matrix preset"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'subs-matrix',
            '--numsims', '1',
            '--outputpath', str(tmp_path),
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0
        assert (tmp_path / "msa_0.fasta").exists()

    def test_preset_dna_runs(self, runner, tmp_path):
        """Test running with the dna preset"""
        result = runner.invoke(cli, [
            'run',
            '--preset', 'dna',
            '--numsims', '1',
            '--outputpath', str(tmp_path),
            '--loglevel', 'WARNING',
        ])
        assert result.exit_code == 0
        assert (tmp_path / "msa_0.fasta").exists()

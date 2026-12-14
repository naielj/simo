"""Tests for output_manager.py file output handling.

Covers FileOutputManager class with SPLIT, AGGREGATE, and NONE modes.
"""
import pytest
from pathlib import Path
from unittest.mock import patch

from simo.output_manager import FileOutputManager
from simo.io_mode import OutputMode
from simo.msa import MSA
from simo.config import SimulationConfig


@pytest.fixture
def basic_config():
    """Basic simulation config for testing."""
    return SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=20,
        insertion_rate=0.1,
        deletion_rate=0.1,
        random_seed=42,
        save_root=False,
        unalign=False,
    )


@pytest.fixture
def sample_msa():
    """Sample MSA for testing output."""
    return MSA({"A": ["A", "C", "G"], "B": ["T", "A", "C"]}, sequence_type="dna")


class TestFileOutputManagerInit:
    """Tests for FileOutputManager.__init__ validation."""

    def test_init_requires_output_dir(self):
        """FileOutputManager should reject None output_dir."""
        with pytest.raises(ValueError, match="output_dir parameter is required"):
            FileOutputManager(output_dir=None, mode=OutputMode.SPLIT)

    def test_init_requires_mode(self, tmp_path):
        """FileOutputManager should reject None mode."""
        with pytest.raises(ValueError, match="mode parameter is required"):
            FileOutputManager(output_dir=tmp_path, mode=None)

    def test_init_accepts_valid_params(self, tmp_path):
        """FileOutputManager should accept valid parameters."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)
        assert manager.output_dir == tmp_path
        assert manager.output_mode == OutputMode.SPLIT

    def test_init_accepts_string_path(self, tmp_path):
        """FileOutputManager should convert string path to Path."""
        manager = FileOutputManager(output_dir=str(tmp_path), mode=OutputMode.SPLIT)
        assert manager.output_dir == tmp_path

    def test_init_accepts_custom_filename(self, tmp_path):
        """FileOutputManager should store custom output filename."""
        manager = FileOutputManager(
            output_dir=tmp_path, mode=OutputMode.AGGREGATE, output_filename="custom.fasta"
        )
        assert manager._output_filename == "custom.fasta"


class TestSetupOutputDirectory:
    """Tests for FileOutputManager.setup_output_directory."""

    def test_setup_directory_creates_path(self, tmp_path):
        """setup_output_directory should create the directory."""
        output_dir = tmp_path / "new_dir"
        manager = FileOutputManager(output_dir=output_dir, mode=OutputMode.SPLIT)

        manager.setup_output_directory()

        assert output_dir.exists()

    def test_setup_directory_creates_nested_path(self, tmp_path):
        """setup_output_directory should create nested directories."""
        output_dir = tmp_path / "nested" / "deeply" / "output"
        manager = FileOutputManager(output_dir=output_dir, mode=OutputMode.SPLIT)

        manager.setup_output_directory()

        assert output_dir.exists()

    def test_setup_directory_skips_none_mode(self, tmp_path):
        """setup_output_directory should skip creation for NONE mode."""
        output_dir = tmp_path / "should_not_exist"
        manager = FileOutputManager(output_dir=output_dir, mode=OutputMode.NONE)

        manager.setup_output_directory()

        assert not output_dir.exists()

    def test_setup_directory_handles_existing_dir(self, tmp_path):
        """setup_output_directory should succeed if directory exists."""
        output_dir = tmp_path / "existing"
        output_dir.mkdir()
        manager = FileOutputManager(output_dir=output_dir, mode=OutputMode.SPLIT)

        manager.setup_output_directory()  # Should not raise

        assert output_dir.exists()

    def test_setup_directory_raises_on_permission_error(self, tmp_path):
        """setup_output_directory should raise OSError on permission issues."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with patch.object(Path, "mkdir", side_effect=PermissionError("denied")):
            with pytest.raises(OSError, match="Failed to setup output directory"):
                manager.setup_output_directory()


class TestWriteSimulationResult:
    """Tests for FileOutputManager.write_simulation_result."""

    def test_write_result_validates_msa(self, tmp_path, basic_config):
        """write_simulation_result should reject None MSA."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with pytest.raises(ValueError, match="msa parameter is required"):
            manager.write_simulation_result(None, 0, basic_config)

    def test_write_result_validates_index_negative(self, tmp_path, basic_config, sample_msa):
        """write_simulation_result should reject negative index."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with pytest.raises(ValueError, match="non-negative integer"):
            manager.write_simulation_result(sample_msa, -1, basic_config)

    def test_write_result_validates_index_type(self, tmp_path, basic_config, sample_msa):
        """write_simulation_result should reject non-integer index."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with pytest.raises(ValueError, match="non-negative integer"):
            manager.write_simulation_result(sample_msa, 1.5, basic_config)

    def test_write_result_validates_config(self, tmp_path, sample_msa):
        """write_simulation_result should reject None config."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with pytest.raises(ValueError, match="config parameter is required"):
            manager.write_simulation_result(sample_msa, 0, None)

    def test_write_result_none_mode_skips(self, tmp_path, basic_config, sample_msa):
        """write_simulation_result should skip writing for NONE mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.NONE)

        manager.write_simulation_result(sample_msa, 0, basic_config)

        # No files should be created
        assert list(tmp_path.glob("*.fasta")) == []

    @patch("simo.output_manager.write_msa")
    def test_write_result_split_mode(self, mock_write_msa, tmp_path, basic_config, sample_msa):
        """write_simulation_result should call write_msa for SPLIT mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        manager.write_simulation_result(sample_msa, 0, basic_config)

        mock_write_msa.assert_called_once()
        call_kwargs = mock_write_msa.call_args.kwargs
        assert call_kwargs["msa"] == sample_msa
        assert call_kwargs["mode"] == OutputMode.SPLIT
        assert call_kwargs["simulation_index"] == 0

    @patch("simo.output_manager.write_msa")
    def test_write_result_aggregate_mode(self, mock_write_msa, tmp_path, basic_config, sample_msa):
        """write_simulation_result should call write_msa for AGGREGATE mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)

        manager.write_simulation_result(sample_msa, 0, basic_config)

        mock_write_msa.assert_called_once()
        call_kwargs = mock_write_msa.call_args.kwargs
        assert call_kwargs["mode"] == OutputMode.AGGREGATE

    @patch("simo.output_manager.write_msa")
    def test_write_result_tracks_aggregate_file(
        self, mock_write_msa, tmp_path, basic_config, sample_msa
    ):
        """write_simulation_result should track aggregate file for cleanup."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)

        manager.write_simulation_result(sample_msa, 0, basic_config)

        expected_file = tmp_path / "tree_all_msas.fasta"
        assert expected_file in manager._aggregate_files

    @patch("simo.output_manager.write_msa")
    def test_write_result_tracks_custom_aggregate_file(
        self, mock_write_msa, tmp_path, basic_config, sample_msa
    ):
        """write_simulation_result should track custom aggregate filename."""
        manager = FileOutputManager(
            output_dir=tmp_path, mode=OutputMode.AGGREGATE, output_filename="custom.fasta"
        )

        manager.write_simulation_result(sample_msa, 0, basic_config)

        expected_file = tmp_path / "custom.fasta"
        assert expected_file in manager._aggregate_files

    @patch("simo.output_manager.write_msa", side_effect=IOError("Write failed"))
    def test_write_result_wraps_exception(
        self, mock_write_msa, tmp_path, basic_config, sample_msa
    ):
        """write_simulation_result should wrap exceptions in OSError."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with pytest.raises(OSError, match="Failed to write simulation 0 result"):
            manager.write_simulation_result(sample_msa, 0, basic_config)


class TestCleanupPartialOutputs:
    """Tests for FileOutputManager.cleanup_partial_outputs."""

    def test_cleanup_none_mode_skips(self, tmp_path):
        """cleanup_partial_outputs should do nothing for NONE mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.NONE)
        # Create a file that should not be deleted
        (tmp_path / "msa_0.fasta").write_text("test")

        manager.cleanup_partial_outputs()

        assert (tmp_path / "msa_0.fasta").exists()

    def test_cleanup_split_removes_msa_files(self, tmp_path):
        """cleanup_partial_outputs should remove msa_*.fasta files in SPLIT mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)
        manager.setup_output_directory()

        (tmp_path / "msa_0.fasta").write_text("test")
        (tmp_path / "msa_1.fasta").write_text("test")
        (tmp_path / "other.txt").write_text("keep")

        manager.cleanup_partial_outputs()

        assert not (tmp_path / "msa_0.fasta").exists()
        assert not (tmp_path / "msa_1.fasta").exists()
        assert (tmp_path / "other.txt").exists()

    def test_cleanup_split_removes_root_files(self, tmp_path):
        """cleanup_partial_outputs should remove root_sequence_*.fasta files."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)
        manager.setup_output_directory()

        (tmp_path / "root_sequence_0.fasta").write_text("test")
        (tmp_path / "root_sequence_1.fasta").write_text("test")

        manager.cleanup_partial_outputs()

        assert not (tmp_path / "root_sequence_0.fasta").exists()
        assert not (tmp_path / "root_sequence_1.fasta").exists()

    def test_cleanup_split_removes_unaligned_files(self, tmp_path):
        """cleanup_partial_outputs should remove unaligned_sequences_*.fasta files."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)
        manager.setup_output_directory()

        (tmp_path / "unaligned_sequences_0.fasta").write_text("test")

        manager.cleanup_partial_outputs()

        assert not (tmp_path / "unaligned_sequences_0.fasta").exists()

    def test_cleanup_aggregate_removes_tracked_files(self, tmp_path):
        """cleanup_partial_outputs should remove tracked aggregate files."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)
        manager.setup_output_directory()

        # Simulate tracking an aggregate file
        aggregate_file = tmp_path / "tree_all_msas.fasta"
        aggregate_file.write_text("test")
        manager._aggregate_files.add(aggregate_file)

        manager.cleanup_partial_outputs()

        assert not aggregate_file.exists()

    def test_cleanup_aggregate_removes_gz_files(self, tmp_path):
        """cleanup_partial_outputs should remove *_all_msas.fasta.gz files."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)
        manager.setup_output_directory()

        (tmp_path / "tree_all_msas.fasta.gz").write_text("test")

        manager.cleanup_partial_outputs()

        assert not (tmp_path / "tree_all_msas.fasta.gz").exists()

    def test_cleanup_handles_missing_files(self, tmp_path):
        """cleanup_partial_outputs should handle already-missing files gracefully."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)
        manager.setup_output_directory()

        # Track a file that doesn't exist
        manager._aggregate_files.add(tmp_path / "nonexistent.fasta")

        manager.cleanup_partial_outputs()  # Should not raise

    def test_cleanup_logs_warning_on_error(self, tmp_path, caplog):
        """cleanup_partial_outputs should log warning on cleanup errors."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)

        with patch.object(Path, "glob", side_effect=OSError("Permission denied")):
            manager.cleanup_partial_outputs()  # Should not raise

        assert "Failed to cleanup partial outputs" in caplog.text


class TestProperties:
    """Tests for FileOutputManager properties."""

    def test_output_dir_property(self, tmp_path):
        """output_dir property should return configured path."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.SPLIT)
        assert manager.output_dir == tmp_path

    def test_output_mode_property(self, tmp_path):
        """output_mode property should return configured mode."""
        manager = FileOutputManager(output_dir=tmp_path, mode=OutputMode.AGGREGATE)
        assert manager.output_mode == OutputMode.AGGREGATE

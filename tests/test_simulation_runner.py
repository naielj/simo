"""Tests for simulation_runner.py orchestration logic.

Covers SimulationRunner class and run_simulations_to_file function.
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from simo.simulation_runner import SimulationRunner, run_simulations_to_file
from simo.msa import MSA


class MockSimulator:
    """Mock simulator with proper interface for testing."""

    def __init__(self, msa_factory=None):
        self._msa_factory = msa_factory or self._default_msa
        self._init_calls = []
        self._run_calls = []

    def _default_msa(self):
        return MSA({"A": ["A", "C"], "B": ["G", "T"]}, sequence_type="dna")

    def _init_simulation_state(self, index: int) -> None:
        self._init_calls.append(index)

    def run_simulation(self) -> MSA:
        self._run_calls.append(len(self._run_calls))
        return self._msa_factory()


class TestSimulationRunnerInit:
    """Tests for SimulationRunner.__init__ validation."""

    def test_init_requires_simulator(self):
        """SimulationRunner should reject None simulator."""
        with pytest.raises(ValueError, match="simulator parameter is required"):
            SimulationRunner(None)

    def test_init_validates_run_simulation_method(self):
        """SimulationRunner should reject objects without run_simulation method."""

        class NoRunMethod:
            def _init_simulation_state(self, index):
                pass

        with pytest.raises(TypeError, match="must have a 'run_simulation' method"):
            SimulationRunner(NoRunMethod())

    def test_init_validates_init_state_method(self):
        """SimulationRunner should reject objects without _init_simulation_state."""

        class NoInitMethod:
            def run_simulation(self):
                pass

        with pytest.raises(TypeError, match="must have a '_init_simulation_state' method"):
            SimulationRunner(NoInitMethod())

    def test_init_accepts_valid_simulator(self):
        """SimulationRunner should accept objects with required interface."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)
        assert runner._simulator is simulator


class TestRunSingleSimulation:
    """Tests for SimulationRunner.run_single_simulation."""

    def test_run_single_simulation_success(self):
        """Single simulation should reset state and return MSA."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        result = runner.run_single_simulation(0)

        assert isinstance(result, MSA)
        assert simulator._init_calls == [0]
        assert len(simulator._run_calls) == 1

    def test_run_single_simulation_with_index(self):
        """Simulation index should be passed to state initialization."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        runner.run_single_simulation(5)

        assert simulator._init_calls == [5]

    def test_run_single_simulation_invalid_index_negative(self):
        """Negative simulation index should raise ValueError."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        with pytest.raises(ValueError, match="non-negative integer"):
            runner.run_single_simulation(-1)

    def test_run_single_simulation_invalid_index_type(self):
        """Non-integer simulation index should raise ValueError."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        with pytest.raises(ValueError, match="non-negative integer"):
            runner.run_single_simulation(1.5)

    def test_run_single_simulation_propagates_exception(self):
        """Errors during simulation should propagate."""

        def raise_error():
            raise RuntimeError("Simulation failed")

        simulator = MockSimulator(msa_factory=raise_error)
        runner = SimulationRunner(simulator)

        with pytest.raises(RuntimeError, match="Simulation failed"):
            runner.run_single_simulation(0)


class TestRunMultipleSimulations:
    """Tests for SimulationRunner.run_multiple_simulations."""

    def test_run_multiple_simulations_success(self):
        """Multiple simulations should run sequentially and return list."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        results = runner.run_multiple_simulations(3)

        assert len(results) == 3
        assert all(isinstance(msa, MSA) for msa in results)
        assert simulator._init_calls == [0, 1, 2]
        assert len(simulator._run_calls) == 3

    def test_run_multiple_simulations_with_callback(self):
        """Progress callback should be called after each simulation."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)
        callback_calls = []

        def callback(index):
            callback_calls.append(index)

        runner.run_multiple_simulations(3, progress_callback=callback)

        assert callback_calls == [0, 1, 2]

    def test_run_multiple_simulations_invalid_n_sims_zero(self):
        """Zero n_sims should raise ValueError."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        with pytest.raises(ValueError, match="positive integer"):
            runner.run_multiple_simulations(0)

    def test_run_multiple_simulations_invalid_n_sims_negative(self):
        """Negative n_sims should raise ValueError."""
        simulator = MockSimulator()
        runner = SimulationRunner(simulator)

        with pytest.raises(ValueError, match="positive integer"):
            runner.run_multiple_simulations(-1)

    def test_run_multiple_simulations_propagates_exception(self):
        """Errors during batch should propagate."""
        call_count = 0

        def fail_on_second():
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Second simulation failed")
            return MSA({"A": ["A"], "B": ["G"]}, sequence_type="dna")

        simulator = MockSimulator(msa_factory=fail_on_second)
        runner = SimulationRunner(simulator)

        with pytest.raises(RuntimeError, match="Second simulation failed"):
            runner.run_multiple_simulations(3)


class TestRunSimulationsToFile:
    """Tests for run_simulations_to_file function."""

    def test_run_simulations_to_file_success(self, tmp_path):
        """Simulations should be written to file."""
        simulator = MockSimulator()
        output_path = tmp_path / "output.fasta"

        run_simulations_to_file(simulator, 2, output_path)

        assert output_path.exists()
        content = output_path.read_text()
        assert ">A" in content
        assert ">B" in content

    def test_run_simulations_to_file_with_callback(self, tmp_path):
        """Progress callback should be invoked for each replicate."""
        simulator = MockSimulator()
        output_path = tmp_path / "output.fasta"
        callback_calls = []

        run_simulations_to_file(
            simulator, 3, output_path, progress_callback=lambda i: callback_calls.append(i)
        )

        assert callback_calls == [0, 1, 2]

    def test_run_simulations_to_file_requires_simulator(self, tmp_path):
        """None simulator should raise ValueError."""
        output_path = tmp_path / "output.fasta"

        with pytest.raises(ValueError, match="simulator parameter is required"):
            run_simulations_to_file(None, 1, output_path)

    def test_run_simulations_to_file_invalid_n_replicates_zero(self, tmp_path):
        """Zero n_replicates should raise ValueError."""
        simulator = MockSimulator()
        output_path = tmp_path / "output.fasta"

        with pytest.raises(ValueError, match="positive integer"):
            run_simulations_to_file(simulator, 0, output_path)

    def test_run_simulations_to_file_invalid_n_replicates_negative(self, tmp_path):
        """Negative n_replicates should raise ValueError."""
        simulator = MockSimulator()
        output_path = tmp_path / "output.fasta"

        with pytest.raises(ValueError, match="positive integer"):
            run_simulations_to_file(simulator, -5, output_path)

    def test_run_simulations_to_file_fails_on_missing_parent_dirs(self, tmp_path):
        """Missing parent directories should raise OSError."""
        simulator = MockSimulator()
        output_path = tmp_path / "nested" / "dir" / "output.fasta"

        with pytest.raises(OSError, match="Failed to write simulations"):
            run_simulations_to_file(simulator, 1, output_path)

    def test_run_simulations_to_file_wraps_os_error(self, tmp_path):
        """Write errors should be wrapped in OSError."""

        def fail_to_fasta():
            raise IOError("Disk full")

        mock_msa = MagicMock()
        mock_msa.to_fasta.side_effect = fail_to_fasta
        simulator = MockSimulator(msa_factory=lambda: mock_msa)
        output_path = tmp_path / "output.fasta"

        with pytest.raises(OSError, match="Failed to write simulations"):
            run_simulations_to_file(simulator, 1, output_path)

    def test_run_simulations_to_file_separates_msas(self, tmp_path):
        """Multiple MSAs should be separated by newlines."""
        simulator = MockSimulator()
        output_path = tmp_path / "output.fasta"

        run_simulations_to_file(simulator, 3, output_path)

        content = output_path.read_text()
        # Count MSA blocks (each has 2 sequences A and B)
        assert content.count(">A") == 3
        assert content.count(">B") == 3

    def test_run_simulations_to_file_accepts_string_path(self, tmp_path):
        """String paths should be accepted."""
        simulator = MockSimulator()
        output_path = str(tmp_path / "output.fasta")

        run_simulations_to_file(simulator, 1, output_path)

        assert Path(output_path).exists()

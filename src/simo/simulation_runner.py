"""Pure simulation orchestration without CLI dependencies.

Handles simulation loops, state resets, progress callbacks, and error recovery.
"""
import logging
import time
from pathlib import Path
from typing import List, Optional, Callable, Union

from simo.simulator import Simulator
from simo.msa import MSA

logger = logging.getLogger(__name__)


class SimulationRunner:
    """Pure simulation orchestration without CLI dependencies"""

    def __init__(self, simulator: Simulator):
        """
        Initialize simulation runner with simulator.

        Args:
            simulator: Simulator instance to run simulations with
        """
        if simulator is None:
            raise ValueError("simulator parameter is required and cannot be None")

        # Use duck typing to validate simulator interface
        if not hasattr(simulator, 'run_simulation'):
            raise TypeError(f"simulator must have a 'run_simulation' method, got {type(simulator)}")
        if not hasattr(simulator, '_init_simulation_state'):
            raise TypeError(f"simulator must have a '_init_simulation_state' method, got {type(simulator)}")

        self._simulator = simulator
    
    def run_single_simulation(self, simulation_index: int) -> MSA:
        """
        Run a single simulation with proper state management
        
        Args:
            simulation_index: Index of the simulation for state initialization
            
        Returns:
            MSA object from the simulation
        """
        if not isinstance(simulation_index, int) or simulation_index < 0:
            raise ValueError("simulation_index must be a non-negative integer")
            
        try:
            start_time = time.perf_counter()
            
            # Reset simulator state for this simulation
            self._simulator._init_simulation_state(simulation_index)
            
            # Run the simulation
            msa = self._simulator.run_simulation()
            
            end_time = time.perf_counter()
            
            logger.debug("Simulation %d completed in %.2f seconds", simulation_index + 1, end_time - start_time)
                
            return msa
            
        except Exception as e:
            logger.error("Simulation %d failed: %r", simulation_index + 1, e)
            raise
    
    def run_multiple_simulations(self, n_sims: int, progress_callback: Optional[Callable[[int], None]] = None) -> List[MSA]:
        """
        Run multiple simulations with progress tracking
        
        Args:
            n_sims: Number of simulations to run
            progress_callback: Optional callback called after each simulation with current index
            
        Returns:
            List of MSA objects from all simulations
        """
        if not isinstance(n_sims, int) or n_sims <= 0:
            raise ValueError("n_sims must be a positive integer")
            
        logger.info("Starting %d simulation(s)...", n_sims)
            
        results = []
        
        try:
            for i in range(n_sims):
                msa = self.run_single_simulation(i)
                results.append(msa)
                
                if progress_callback:
                    progress_callback(i)
                
            logger.info("run_done n_sims=%d status=ok", n_sims)
                
            return results
            
        except Exception as e:
            logger.error("simulation_batch status=failed error=%r", e)
            raise


def run_simulations_to_file(
    simulator: Simulator,
    n_replicates: int,
    output_path: Union[str, Path],
    progress_callback: Optional[Callable[[int], None]] = None,
) -> None:
    """
    Run multiple simulations and write all replicates to a single FASTA file.

    This is a high-level convenience function for batch simulations where
    I/O efficiency is critical. All MSAs are written sequentially to a
    single file, matching the output format of tools like AliSim.

    Args:
        simulator: Simulator instance to run simulations with
        n_replicates: Number of simulations to run
        output_path: Path to output FASTA file
        progress_callback: Optional callback called after each simulation with current index

    Raises:
        ValueError: If n_replicates <= 0 or simulator is None
        OSError: If output file cannot be written

    Example:
        >>> from simo.config import SimulationConfig
        >>> from simo.simulator import Simulator
        >>> config = SimulationConfig(tree="(A:0.1,B:0.1);", root_length=100, ...)
        >>> simulator = Simulator(config)
        >>> run_simulations_to_file(simulator, 1000, "output.fasta")
    """
    if simulator is None:
        raise ValueError("simulator parameter is required and cannot be None")
    if not isinstance(n_replicates, int) or n_replicates <= 0:
        raise ValueError("n_replicates must be a positive integer")

    output_path = Path(output_path)

    logger.info("Starting batch simulation: %d replicates -> %s", n_replicates, output_path)

    try:
        start_time = time.perf_counter()

        with open(output_path, 'w') as f:
            for i in range(n_replicates):
                # Reset simulator state for this simulation
                simulator._init_simulation_state(i)

                # Run simulation
                msa = simulator.run_simulation()

                # Write FASTA to file
                f.write(msa.to_fasta())

                # Add separator between MSAs (except after last one)
                if i < n_replicates - 1:
                    f.write('\n')

                # Progress callback
                if progress_callback:
                    progress_callback(i)

                # Log progress periodically
                if (i + 1) % 100 == 0:
                    logger.info("Progress: %d/%d replicates completed", i + 1, n_replicates)

        end_time = time.perf_counter()
        elapsed = end_time - start_time

        logger.info(
            "Batch simulation complete: %d replicates in %.2f seconds (%.2f sec/replicate) -> %s",
            n_replicates, elapsed, elapsed / n_replicates, output_path
        )

    except Exception as e:
        logger.error("Batch simulation failed: %r", e)
        raise OSError(f"Failed to write simulations to {output_path}: {e}") from e
"""Handles all file output operations with configurable behavior.

Manages file paths, output modes, directory creation, and cleanup.
"""
import logging
from pathlib import Path
from typing import Optional

from simo.msa import MSA
from simo.io_mode import OutputMode
from simo.config import SimulationConfig
from simo.alignment_io import write_msa

logger = logging.getLogger(__name__)


class FileOutputManager:
    """Handles all file output operations with configurable behavior"""

    def __init__(
        self,
        output_dir: Path,
        mode: OutputMode,
        output_filename: Optional[str] = None
    ):
        """
        Initialize file output manager.

        Args:
            output_dir: Directory path for output files
            mode: Output mode (SPLIT, AGGREGATE, or NONE)
            output_filename: Optional custom filename for aggregate mode
        """
        if output_dir is None:
            raise ValueError("output_dir parameter is required and cannot be None")
        if mode is None:
            raise ValueError("mode parameter is required and cannot be None")

        self._output_dir = Path(output_dir)
        self._mode = mode
        self._output_filename = output_filename

        # Track aggregate files for cleanup
        self._aggregate_files = set()
    
    def setup_output_directory(self) -> None:
        """Create output directory structure and validate permissions"""
        if self._mode == OutputMode.NONE:
            logger.debug("Output mode NONE: skipping directory setup")
            return
            
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            
            # Test write permissions
            test_file = self._output_dir / ".simo_write_test"
            test_file.write_text("test")
            test_file.unlink()
            
            logger.debug("Output directory ready: %s", self._output_dir)
                
        except OSError as e:
            error_msg = f"Failed to setup output directory {self._output_dir}: {e}"
            logger.error(error_msg)
            raise OSError(error_msg) from e
    
    def write_simulation_result(
        self, 
        msa: MSA, 
        index: int, 
        config: SimulationConfig, 
        root_seq: Optional[object] = None
    ) -> None:
        """
        Write simulation result using configured output mode
        
        Args:
            msa: Multiple sequence alignment to write
            index: Simulation index for filename generation
            config: Simulation configuration for output options
            root_seq: Optional root sequence for inclusion
        """
        if msa is None:
            raise ValueError("msa parameter is required and cannot be None")
        if not isinstance(index, int) or index < 0:
            raise ValueError("index must be a non-negative integer")
        if config is None:
            raise ValueError("config parameter is required and cannot be None")
            
        if self._mode == OutputMode.NONE:
            logger.debug("Output mode NONE: skipping file write for simulation %d", index)
            return
            
        try:
            # Use existing write_msa function from alignment_io
            write_msa(
                msa=msa,
                output_dir=self._output_dir,
                simulation_index=index,
                mode=self._mode,
                tree_name="tree",  # Default tree name
                include_root=config.save_root,
                include_unaligned=config.unalign,
                root_sequence=root_seq,
                sequence_type=config.sequence_type,
                output_filename=self._output_filename
            )

            # Track aggregate files for cleanup
            if self._mode == OutputMode.AGGREGATE:
                if self._output_filename:
                    aggregate_file = self._output_dir / self._output_filename
                else:
                    aggregate_file = self._output_dir / "tree_all_msas.fasta"
                self._aggregate_files.add(aggregate_file)
                
        except Exception as e:
            error_msg = f"Failed to write simulation {index} result: {e}"
            logger.error(error_msg)
            raise OSError(error_msg) from e
    
    def cleanup_partial_outputs(self) -> None:
        """Remove partial output files in case of failed runs"""
        if self._mode == OutputMode.NONE:
            return
            
        try:
            files_removed = 0
            
            if self._mode == OutputMode.SPLIT:
                # Clean up individual MSA files
                for msa_file in self._output_dir.glob("msa_*.fasta"):
                    msa_file.unlink()
                    files_removed += 1
                    
                # Clean up root sequence files
                for root_file in self._output_dir.glob("root_sequence_*.fasta"):
                    root_file.unlink()
                    files_removed += 1
                    
                # Clean up unaligned sequence files
                for unaligned_file in self._output_dir.glob("unaligned_sequences_*.fasta"):
                    unaligned_file.unlink()
                    files_removed += 1
                    
            elif self._mode == OutputMode.AGGREGATE:
                # Clean up aggregate files
                for aggregate_file in self._aggregate_files:
                    if aggregate_file.exists():
                        aggregate_file.unlink()
                        files_removed += 1
                        
                # Also check for compressed versions
                for gz_file in self._output_dir.glob("*_all_msas.fasta.gz"):
                    gz_file.unlink()
                    files_removed += 1
            
            if files_removed > 0:
                logger.warning(
                    "cleanup_partial_outputs files_removed=%d", files_removed
                )

        except Exception as e:
            logger.warning("Failed to cleanup partial outputs: %r", e)
    
    @property
    def output_dir(self) -> Path:
        """Get the output directory path"""
        return self._output_dir
        
    @property
    def output_mode(self) -> OutputMode:
        """Get the configured output mode"""
        return self._mode
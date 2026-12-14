from dataclasses import dataclass
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Constants for validation
MAX_SAFE_RATE = 1000.0  # Maximum safe indel rate
MIN_STABLE_ZIPF_ALPHA = 1.01  # Minimum zipf_alpha for numerical stability
MAX_REASONABLE_ZIPF_ALPHA = 10.0  # Maximum reasonable zipf_alpha
MAX_REASONABLE_TRUNCATION = 10000  # Maximum reasonable truncation
MAX_REASONABLE_LENGTH = 1000000  # Maximum reasonable sequence length
MAX_RANDOM_SEED = 2**31 - 1  # Maximum random seed value
MIN_SUBSTITUTION_RATE = 1e-10  # Minimum substitution rate for numerical stability

PROTEIN_MODELS = {'jtt', 'wag', 'lg'}
DNA_MODELS = {'jc'}

@dataclass
class SimulationConfig:
    """
    Configuration class for simulation parameters.

    This class encapsulates all necessary parameters required for a sequence
    simulation, including rates for insertion and deletion, Zipf distribution
    parameters, tree topology in Newick format, and other simulation-specific
    settings. It also performs validation on the provided parameters to ensure
    consistent configurations for simulation.

    Attributes:
        insertion_rate (float): Rate of insertions in the simulation. Must be
            non-negative.
        deletion_rate (float): Rate of deletions in the simulation. Must be
            non-negative.
        zipf_alpha (float): Alpha value for the Zipf distribution. Must be greater
            than 1.0.
        truncation (int): Truncation length for sequences. Must be a positive value.
        tree (str): Newick formatted phylogenetic tree representing the topology
            for the simulation. Must be a valid Newick tree string.
        random_seed (int, optional): Seed for random number generation, enabling
            reproducibility. If not provided, randomness is not seeded.
        root_length (int): Initial length of the root sequence. Must be positive.
        substitution_algorithm: matrix=closed form P_t. and gillespie is stochastic
    """

    def __init__(
        self,
        insertion_rate: float = 0.1,
        deletion_rate: float = 0.1,
        zipf_alpha: float = 1.7,
        truncation: int = 50,
        tree: str = "(A:0.5,B:0.5);",
        random_seed: Optional[int] = None,
        root_length: int = 100,
        sequence_type: str = 'string',
        substitution_rate: float = 1.0,
        substitution_model: str = 'jtt',
        substitution_algorithm: str = 'matrix',  # or 'gillespie'
        enable_substitutions: bool = False,
        save_root: bool = False,
        unalign: bool = False,
        # Rate variation parameters
        enable_substitution_rate_variation: bool = False,
        gamma_alpha: float = 1,
        gamma_categories: int = 4,
        # Evolution mode
        evolution_mode: str = "three_phase",
    ):
        self.insertion_rate = insertion_rate
        self.deletion_rate = deletion_rate
        self.zipf_alpha = zipf_alpha
        self.truncation = truncation
        self.tree = tree
        self.random_seed = random_seed
        self.root_length = root_length
        self.sequence_type = sequence_type
        self.substitution_rate = substitution_rate
        self.substitution_model = substitution_model
        self.substitution_algorithm = substitution_algorithm.lower()
        self.enable_substitutions = enable_substitutions
        self.save_root = save_root
        self.unalign = unalign
        # Rate variation parameters
        self.enable_substitution_rate_variation = enable_substitution_rate_variation
        self.gamma_alpha = gamma_alpha
        self.gamma_categories = gamma_categories
        # Evolution mode
        self.evolution_mode = evolution_mode
        # Choose optimal integer type based on expected sequence size
        # Account for growth during simulation (insertions can significantly increase size)
        max_expected_size = self.root_length * 10  # Conservative growth estimate
        if max_expected_size <= 255:
            self.dtype = np.uint8
        elif max_expected_size <= 65535:
            self.dtype = np.uint16
        else:
            self.dtype = np.uint32
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate configuration values"""
        # Validate indel rates (match test expectations)
        if self.insertion_rate < 0:
            raise ValueError("Indel rate must be positive")
        if self.deletion_rate < 0:
            raise ValueError("Indel rate must be positive")
        if self.insertion_rate > MAX_SAFE_RATE:
            raise ValueError(f"insertion_rate {self.insertion_rate} is too large (max: {MAX_SAFE_RATE})")
        if self.deletion_rate > MAX_SAFE_RATE:
            raise ValueError(f"deletion_rate {self.deletion_rate} is too large (max: {MAX_SAFE_RATE})")
        
        # Validate zipf_alpha (match test expectations)
        if self.zipf_alpha <= 1.0:
            raise ValueError("Zipf alpha must be greater than 1.0")
        if self.zipf_alpha < MIN_STABLE_ZIPF_ALPHA:
            raise ValueError(f"zipf_alpha {self.zipf_alpha} too close to 1.0 (min for stability: {MIN_STABLE_ZIPF_ALPHA})")
        if self.zipf_alpha > MAX_REASONABLE_ZIPF_ALPHA:
            raise ValueError(f"zipf_alpha {self.zipf_alpha} is unreasonably large (max: {MAX_REASONABLE_ZIPF_ALPHA})")
        
        # Validate truncation (match test expectations)
        if self.truncation <= 0:
            raise ValueError("Truncation must be positive")
        if self.truncation > MAX_REASONABLE_TRUNCATION:
            raise ValueError(f"truncation {self.truncation} is unreasonably large (max: {MAX_REASONABLE_TRUNCATION})")
        
        # Validate root_length (match test expectations)
        if self.root_length <= 0:
            raise ValueError("Root length must be positive")
        if self.root_length > MAX_REASONABLE_LENGTH:
            raise ValueError(f"root_length {self.root_length} is unreasonably large (max: {MAX_REASONABLE_LENGTH})")
        
        # Validate random_seed
        if self.random_seed is not None:
            if not isinstance(self.random_seed, int):
                raise ValueError("random_seed must be an integer or None")
            if self.random_seed < 0:
                raise ValueError("random_seed must be non-negative")
            if self.random_seed > MAX_RANDOM_SEED:
                raise ValueError(f"random_seed {self.random_seed} is too large (max: {MAX_RANDOM_SEED})")
        
        # Validate tree format (more lenient to handle trees from files, match test expectations)
        if not self.tree or not isinstance(self.tree, str):
            raise ValueError("Invalid Newick tree format")
        
        tree_trimmed = self.tree.strip()
        if not tree_trimmed:
            raise ValueError("Invalid Newick tree format")
            
        # Check for balanced parentheses
        if tree_trimmed.count("(") != tree_trimmed.count(")"):
            raise ValueError("Invalid Newick tree format")
        
        # Semicolon requirement:
        # - The Newick parser (tree_from_newick_format) requires a trailing semicolon
        # - Config validation does not require it here to allow flexible input
        # - The simulator will add a semicolon if missing when constructing file paths
        
        # Validate substitution parameters
        if self.substitution_algorithm not in {"matrix", "gillespie"}:
            raise ValueError(
                "substitution_algorithm must be 'matrix' or 'gillespie' "
                f"(got {self.substitution_algorithm})"
            )
        if self.substitution_rate < 0:
            raise ValueError("substitution_rate must be non-negative")
        if self.substitution_rate > MAX_SAFE_RATE:
            raise ValueError(f"substitution_rate {self.substitution_rate} is too large (max: {MAX_SAFE_RATE})")
        
        # Substitution model validation is now handled by the registry at runtime
        # This allows dynamic model loading without hard-coding choices here
        
        if not isinstance(self.enable_substitutions, bool):
            raise ValueError("enable_substitutions must be a boolean")
        
        if not isinstance(self.save_root, bool):
            raise ValueError("save_root must be a boolean")
        
        if not isinstance(self.unalign, bool):
            raise ValueError("unalign must be a boolean")
        
        # Validate substitution-specific parameter combinations
        if self.enable_substitutions:
            if self.substitution_rate < MIN_SUBSTITUTION_RATE:
                raise ValueError(
                    f"substitution_rate must be >= {MIN_SUBSTITUTION_RATE} when "
                    f"enable_substitutions=True (got {self.substitution_rate})"
                )
            model_lower = self.substitution_model.lower()
            if model_lower in PROTEIN_MODELS and self.sequence_type != 'protein':
                raise ValueError(
                    f"Substitution model '{self.substitution_model}' requires sequence_type='protein' "
                    f"(got sequence_type='{self.sequence_type}')"
                )
            if model_lower in DNA_MODELS and self.sequence_type != 'dna':
                raise ValueError(
                    f"Substitution model '{self.substitution_model}' requires sequence_type='dna' "
                    f"(got sequence_type='{self.sequence_type}')"
                )
        
        # Validate rate variation parameters
        if not isinstance(self.enable_substitution_rate_variation, bool):
            raise ValueError("enable_substitution_rate_variation must be a boolean")
        
        if self.enable_substitution_rate_variation:
            if self.gamma_alpha <= 0 or self.gamma_alpha > 100:
                raise ValueError(f"gamma_alpha must be in range (0, 100], got {self.gamma_alpha}")
            if self.gamma_categories < 1 or self.gamma_categories > 20:
                raise ValueError(f"gamma_categories must be in range [1, 20], got {self.gamma_categories}")
            if not self.enable_substitutions:
                raise ValueError("Rate variation requires enable_substitutions=True")

        # Validate evolution mode
        if self.evolution_mode not in {"three_phase", "unified"}:
            raise ValueError(
                f"evolution_mode must be 'three_phase' or 'unified' "
                f"(got '{self.evolution_mode}')"
            )

        # Validate general parameter combinations
        if self.zipf_alpha < 1.5 and self.truncation > 100:
            raise ValueError(f"Incompatible parameters: low zipf_alpha ({self.zipf_alpha}) with high truncation ({self.truncation}) may cause numerical issues")
        
        logger.debug("Simulation configuration validated: %s", self)
        

import pytest
from simo.config import SimulationConfig, MIN_SUBSTITUTION_RATE


class TestSimulationConfig:
    """Test cases for the SimulationConfig class"""

    def test_initialization(self):
        """Test that constructor accepts parameters and sets attributes correctly"""
        # Default initialization
        default = SimulationConfig()
        assert default.insertion_rate == 0.1
        assert default.deletion_rate == 0.1
        assert default.zipf_alpha == 1.7
        assert default.truncation == 50
        assert default.tree == "(A:0.5,B:0.5);"
        assert default.random_seed is None
        assert default.root_length == 100

        # Custom initialization
        custom = SimulationConfig(
            insertion_rate=0.2,
            deletion_rate=0.3,
            zipf_alpha=2.0,
            truncation=100,
            tree="((A:0.1,B:0.2):0.3,C:0.4);",
            random_seed=42,
            root_length=200
        )
        assert custom.insertion_rate == 0.2
        assert custom.deletion_rate == 0.3
        assert custom.zipf_alpha == 2.0
        assert custom.truncation == 100
        assert custom.tree == "((A:0.1,B:0.2):0.3,C:0.4);"
        assert custom.random_seed == 42
        assert custom.root_length == 200

        # Partial initialization (some custom, some defaults)
        partial = SimulationConfig(insertion_rate=0.5, random_seed=123)
        assert partial.insertion_rate == 0.5
        assert partial.deletion_rate == 0.1  # default
        assert partial.random_seed == 123

    def test_negative_insertion_rate(self):
        """Test validation fails for negative insertion rate"""
        with pytest.raises(ValueError, match="Indel rate must be positive"):
            SimulationConfig(insertion_rate=-0.1)

    def test_negative_deletion_rate(self):
        """Test validation fails for negative deletion rate"""
        with pytest.raises(ValueError, match="Indel rate must be positive"):
            SimulationConfig(deletion_rate=-0.1)

    def test_zero_insertion_rate(self):
        """Test zero insertion rate is allowed"""
        config = SimulationConfig(insertion_rate=0.0)
        assert config.insertion_rate == 0.0

    def test_zero_deletion_rate(self):
        """Test zero deletion rate is allowed"""
        config = SimulationConfig(deletion_rate=0.0)
        assert config.deletion_rate == 0.0

    def test_zipf_alpha_too_small(self):
        """Test validation fails for zipf_alpha <= 1.0"""
        with pytest.raises(ValueError, match="Zipf alpha must be greater than 1.0"):
            SimulationConfig(zipf_alpha=1.0)
        
        with pytest.raises(ValueError, match="Zipf alpha must be greater than 1.0"):
            SimulationConfig(zipf_alpha=0.5)

    def test_zipf_alpha_boundary(self):
        """Test zipf_alpha just above 1.0 is allowed"""
        config = SimulationConfig(zipf_alpha=1.01)
        assert config.zipf_alpha == 1.01

    def test_negative_truncation(self):
        """Test validation fails for negative truncation"""
        with pytest.raises(ValueError, match="Truncation must be positive"):
            SimulationConfig(truncation=-1)

    def test_zero_truncation(self):
        """Test validation fails for zero truncation"""
        with pytest.raises(ValueError, match="Truncation must be positive"):
            SimulationConfig(truncation=0)

    def test_positive_truncation(self):
        """Test positive truncation is allowed"""
        config = SimulationConfig(truncation=1)
        assert config.truncation == 1

    def test_negative_root_length(self):
        """Test validation fails for negative root length"""
        with pytest.raises(ValueError, match="Root length must be positive"):
            SimulationConfig(root_length=-1)

    def test_zero_root_length(self):
        """Test validation fails for zero root length"""
        with pytest.raises(ValueError, match="Root length must be positive"):
            SimulationConfig(root_length=0)

    def test_positive_root_length(self):
        """Test positive root length is allowed"""
        config = SimulationConfig(root_length=1)
        assert config.root_length == 1

    def test_empty_tree(self):
        """Test validation fails for empty tree"""
        with pytest.raises(ValueError, match="Invalid Newick tree format"):
            SimulationConfig(tree="")

    def test_unbalanced_parentheses_tree(self):
        """Test validation fails for unbalanced parentheses"""
        with pytest.raises(ValueError, match="Invalid Newick tree format"):
            SimulationConfig(tree="(A:0.1,B:0.2;")
        
        with pytest.raises(ValueError, match="Invalid Newick tree format"):
            SimulationConfig(tree="A:0.1,B:0.2);")

    def test_balanced_parentheses_tree(self):
        """Test valid trees with balanced parentheses"""
        # Simple tree
        config1 = SimulationConfig(tree="(A:0.1,B:0.2);")
        assert config1.tree == "(A:0.1,B:0.2);"
        
        # Complex tree
        config2 = SimulationConfig(tree="((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);")
        assert config2.tree == "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);"
        
        # Tree without distances
        config3 = SimulationConfig(tree="(A,B);")
        assert config3.tree == "(A,B);"

    def test_none_tree(self):
        """Test validation fails for None tree"""
        with pytest.raises(ValueError, match="Invalid Newick tree format"):
            SimulationConfig(tree=None)

    def test_random_seed_none(self):
        """Test None random seed is allowed"""
        config = SimulationConfig(random_seed=None)
        assert config.random_seed is None

    def test_random_seed_zero(self):
        """Test zero random seed is allowed"""
        config = SimulationConfig(random_seed=0)
        assert config.random_seed == 0

    def test_random_seed_negative_rejected(self):
        """Test negative random seed is rejected"""
        with pytest.raises(ValueError, match="random_seed must be non-negative"):
            SimulationConfig(random_seed=-1)

    def test_random_seed_positive(self):
        """Test positive random seed is allowed"""
        config = SimulationConfig(random_seed=123456)
        assert config.random_seed == 123456

    def test_validation_called_on_init(self):
        """Test that validation is called during initialization"""
        # This should succeed
        config = SimulationConfig()
        assert config is not None
        
        # This should fail during __init__ due to validation
        with pytest.raises(ValueError):
            SimulationConfig(zipf_alpha=0.5)

    def test_large_parameter_values(self):
        """Test with large parameter values"""
        config = SimulationConfig(
            insertion_rate=100.0,
            deletion_rate=200.0,
            zipf_alpha=10.0,
            truncation=10000,
            tree="(A:100.0,B:200.0);",
            random_seed=999999999,
            root_length=50000
        )
        assert config.insertion_rate == 100.0
        assert config.deletion_rate == 200.0
        assert config.zipf_alpha == 10.0
        assert config.truncation == 10000
        assert config.root_length == 50000

    def test_floating_point_precision(self):
        """Test with high precision floating point values"""
        config = SimulationConfig(
            insertion_rate=0.123456789,
            deletion_rate=0.987654321,
            zipf_alpha=1.111111111
        )
        assert config.insertion_rate == 0.123456789
        assert config.deletion_rate == 0.987654321
        assert config.zipf_alpha == 1.111111111

    def test_complex_tree_structures(self):
        """Test with various complex tree structures"""
        trees = [
            "(A:0.1,B:0.2);",
            "((A:0.1,B:0.2):0.3,C:0.4);",
            "(((A:0.1,B:0.2):0.3,C:0.4):0.5,D:0.6);",
            "((A:0.1,(B:0.2,C:0.3):0.4):0.5,(D:0.6,E:0.7):0.8);",
            "(A,B,C,D);",  # No distances
            "((A,B),(C,D));",  # Nested without distances
        ]
        
        for tree in trees:
            config = SimulationConfig(tree=tree)
            assert config.tree == tree

    def test_tree_edge_cases(self):
        """Test edge cases for tree validation"""
        # Single node (not really valid but passes basic check)
        config = SimulationConfig(tree="A;")
        assert config.tree == "A;"
        
        # Tree with many levels of nesting
        deep_tree = "((((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1):0.1,E:0.1);"
        config = SimulationConfig(tree=deep_tree)
        assert config.tree == deep_tree

    def test_parameter_combinations(self):
        """Test various combinations of parameters"""
        # High mutation rates
        config1 = SimulationConfig(insertion_rate=1.0, deletion_rate=1.0)
        assert config1.insertion_rate == 1.0
        assert config1.deletion_rate == 1.0
        
        # Very conservative rates
        config2 = SimulationConfig(insertion_rate=0.001, deletion_rate=0.002)
        assert config2.insertion_rate == 0.001
        assert config2.deletion_rate == 0.002
        
        # Extreme zipf alpha
        config3 = SimulationConfig(zipf_alpha=10.0)
        assert config3.zipf_alpha == 10.0

    def test_substitution_rate_zero_rejected_when_substitutions_enabled(self):
        """Test that substitution_rate=0 is rejected when enable_substitutions=True."""
        with pytest.raises(ValueError, match="substitution_rate must be >="):
            SimulationConfig(
                enable_substitutions=True,
                substitution_rate=0.0,
                sequence_type='protein',
            )

    def test_substitution_rate_below_minimum_rejected_when_substitutions_enabled(self):
        """Test that substitution_rate below MIN_SUBSTITUTION_RATE is rejected."""
        with pytest.raises(ValueError, match="substitution_rate must be >="):
            SimulationConfig(
                enable_substitutions=True,
                substitution_rate=MIN_SUBSTITUTION_RATE / 10,
                sequence_type='protein',
            )

    def test_substitution_rate_at_minimum_accepted_when_substitutions_enabled(self):
        """Test that substitution_rate exactly at MIN_SUBSTITUTION_RATE is accepted."""
        config = SimulationConfig(
            enable_substitutions=True,
            substitution_rate=MIN_SUBSTITUTION_RATE,
            sequence_type='protein',
        )
        assert config.substitution_rate == MIN_SUBSTITUTION_RATE

    def test_substitution_rate_zero_allowed_when_substitutions_disabled(self):
        """Test that substitution_rate=0 is fine when enable_substitutions=False."""
        config = SimulationConfig(
            enable_substitutions=False,
            substitution_rate=0.0,
        )
        assert config.substitution_rate == 0.0

    def test_config_immutability_after_creation(self):
        """Test that config can be modified after creation"""
        config = SimulationConfig()

        # Config is not immutable, we can modify values
        original_rate = config.insertion_rate
        config.insertion_rate = 0.5
        assert config.insertion_rate == 0.5
        assert config.insertion_rate != original_rate
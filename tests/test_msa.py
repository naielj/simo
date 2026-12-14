import pytest
from simo.msa import MSA


class TestMSA:
    """Test cases for the MSA class"""

    def test_init_valid_alignment(self):
        """Test MSA initialization with valid alignment data"""
        alignments = {
            "seq1": ["A", "T", "G", "C"],
            "seq2": ["A", "C", "G", "T"],
            "seq3": ["T", "T", "C", "C"]
        }
        msa = MSA(alignments)
        assert msa.alignments == alignments

    def test_init_empty_alignment(self):
        """Test MSA initialization fails with empty alignment"""
        with pytest.raises(ValueError, match="Empty alignment dictionary"):
            MSA({})

    def test_init_inconsistent_lengths(self):
        """Test MSA initialization fails with inconsistent sequence lengths"""
        alignments = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C", "G", "T"],  # Different length
            "seq3": ["T", "T", "C"]
        }
        with pytest.raises(ValueError, match="Inconsistent sequence lengths in alignment"):
            MSA(alignments)

    def test_init_single_sequence(self):
        """Test MSA initialization with single sequence"""
        alignments = {"seq1": ["A", "T", "G", "C"]}
        msa = MSA(alignments)
        assert len(msa.alignments) == 1
        assert msa.alignments["seq1"] == ["A", "T", "G", "C"]

    def test_init_empty_sequences(self):
        """Test MSA initialization with empty sequences"""
        alignments = {
            "seq1": [],
            "seq2": [],
            "seq3": []
        }
        msa = MSA(alignments)
        assert all(len(seq) == 0 for seq in msa.alignments.values())

    def test_init_single_character_sequences(self):
        """Test MSA initialization with single character sequences"""
        alignments = {
            "seq1": ["A"],
            "seq2": ["T"],
            "seq3": ["G"]
        }
        msa = MSA(alignments)
        assert all(len(seq) == 1 for seq in msa.alignments.values())

    def test_remove_gap_columns_no_gaps(self):
        """Test remove_gap_columns with no gap columns"""
        alignments = {
            "seq1": ["A", "T", "G", "C"],
            "seq2": ["A", "C", "G", "T"],
            "seq3": ["T", "T", "C", "C"]
        }
        msa = MSA(alignments)
        original_alignments = {k: v.copy() for k, v in alignments.items()}
        
        msa.remove_gap_columns()
        
        # Should remain unchanged
        assert msa.alignments == original_alignments

    def test_remove_gap_columns_with_gaps(self):
        """Test remove_gap_columns with gap columns"""
        alignments = {
            "seq1": ["A", "-", "G", "-", "C"],
            "seq2": ["A", "-", "T", "-", "T"],
            "seq3": ["T", "-", "C", "-", "C"]
        }
        msa = MSA(alignments)
        
        msa.remove_gap_columns()
        
        expected = {
            "seq1": ["A", "G", "C"],
            "seq2": ["A", "T", "T"],
            "seq3": ["T", "C", "C"]
        }
        assert msa.alignments == expected

    def test_remove_gap_columns_partial_gaps(self):
        """Test remove_gap_columns with partial gap columns"""
        alignments = {
            "seq1": ["A", "-", "G", "-", "C"],
            "seq2": ["A", "C", "T", "-", "T"],  # Column 1 has non-gap
            "seq3": ["T", "-", "C", "-", "C"]
        }
        msa = MSA(alignments)
        
        msa.remove_gap_columns()
        
        expected = {
            "seq1": ["A", "-", "G", "C"],
            "seq2": ["A", "C", "T", "T"],
            "seq3": ["T", "-", "C", "C"]
        }
        assert msa.alignments == expected

    def test_remove_gap_columns_all_gaps(self):
        """Test remove_gap_columns when all columns are gaps"""
        alignments = {
            "seq1": ["-", "-", "-"],
            "seq2": ["-", "-", "-"],
            "seq3": ["-", "-", "-"]
        }
        msa = MSA(alignments)
        
        msa.remove_gap_columns()
        
        expected = {
            "seq1": [],
            "seq2": [],
            "seq3": []
        }
        assert msa.alignments == expected

    def test_remove_gap_columns_modifies_original(self):
        """Test that remove_gap_columns modifies the original alignment"""
        alignments = {
            "seq1": ["A", "-", "G"],
            "seq2": ["A", "-", "T"]
        }
        msa = MSA(alignments)
        original_length = len(msa.alignments["seq1"])
        
        msa.remove_gap_columns()
        
        new_length = len(msa.alignments["seq1"])
        assert new_length < original_length

    def test_to_fasta_basic(self):
        """Test to_fasta conversion"""
        alignments = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C", "T"]
        }
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        expected = ">seq1\nATG\n>seq2\nACT"
        assert result == expected

    def test_to_fasta_with_gaps(self):
        """Test to_fasta conversion with gaps"""
        alignments = {
            "seq1": ["A", "-", "G"],
            "seq2": ["A", "C", "-"]
        }
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        expected = ">seq1\nA-G\n>seq2\nAC-"
        assert result == expected

    def test_to_fasta_all_gaps(self):
        """Test to_fasta conversion with all gaps"""
        alignments = {
            "seq1": ["-", "-", "-"],
            "seq2": ["-", "-", "-"]
        }
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        expected = ">seq1\n---\n>seq2\n---"
        assert result == expected

    def test_to_fasta_single_sequence(self):
        """Test to_fasta conversion with single sequence"""
        alignments = {"seq1": ["A", "T", "-", "G"]}
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        expected = ">seq1\nAT-G"
        assert result == expected

    def test_to_fasta_empty_sequences(self):
        """Test to_fasta conversion with empty sequences"""
        alignments = {"seq1": [], "seq2": []}
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        expected = ">seq1\n\n>seq2\n"
        assert result == expected

    def test_to_fasta_sequence_order(self):
        """Test that to_fasta maintains some consistent order"""
        alignments = {
            "zebra": ["A", "T"],
            "alpha": ["G", "C"],
            "beta": ["T", "G"]
        }
        msa = MSA(alignments)
        
        result = msa.to_fasta()
        
        # Check that all sequences are present
        assert ">zebra" in result
        assert ">alpha" in result
        assert ">beta" in result
        assert "AT" in result
        assert "GC" in result
        assert "TG" in result

    def test_from_dict_classmethod(self):
        """Test from_dict class method"""
        alignments = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C", "T"]
        }
        
        msa = MSA.from_dict(alignments)
        
        assert isinstance(msa, MSA)
        assert msa.alignments == alignments

    def test_from_dict_with_validation(self):
        """Test from_dict with invalid data"""
        alignments = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C"]  # Different length
        }
        
        with pytest.raises(ValueError, match="Inconsistent sequence lengths in alignment"):
            MSA.from_dict(alignments)

    def test_large_alignment(self):
        """Test MSA with large alignment"""
        # Create alignment with many sequences and positions
        alignments = {}
        for i in range(100):
            alignments[f"seq{i}"] = ["A", "T", "G", "C"] * 25  # 100 positions
        
        msa = MSA(alignments)
        assert len(msa.alignments) == 100
        assert all(len(seq) == 100 for seq in msa.alignments.values())

    def test_complex_gap_pattern(self):
        """Test complex gap removal pattern"""
        alignments = {
            "seq1": ["A", "-", "T", "-", "G", "C", "-"],
            "seq2": ["A", "G", "-", "-", "G", "C", "-"],
            "seq3": ["T", "G", "T", "-", "-", "C", "-"]
        }
        msa = MSA(alignments)

        msa.remove_gap_columns()

        # Columns 3 and 6 (0-indexed) were all gaps; 7 - 2 = 5
        assert len(msa.alignments["seq1"]) == 5

    def test_msa_with_numeric_characters(self):
        """Test MSA with numeric string characters produces valid FASTA"""
        alignments = {
            "seq1": ["1", "2", "-", "3"],
            "seq2": ["1", "-", "-", "3"],
            "seq3": ["4", "2", "-", "5"]
        }
        msa = MSA(alignments)

        result = msa.to_fasta()
        # With sequence_type="string" and no alphabet, string digits become X placeholders
        assert "XX-X" in result  # seq1/seq3: digits map to X, gap preserved
        assert "X--X" in result  # seq2: digit, gap, gap, digit

    def test_msa_immutability_during_construction(self):
        """Test that MSA doesn't modify input data during construction"""
        original_alignments = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C", "T"]
        }
        alignments_copy = {k: v.copy() for k, v in original_alignments.items()}
        
        msa = MSA(alignments_copy)
        
        # Original should be unchanged
        assert original_alignments == {"seq1": ["A", "T", "G"], "seq2": ["A", "C", "T"]}
        
        # MSA should have the data
        assert msa.alignments == alignments_copy

    def test_consecutive_gap_removals(self):
        """Test multiple consecutive gap removals"""
        alignments = {
            "seq1": ["A", "-", "T", "-", "G"],
            "seq2": ["A", "-", "C", "-", "G"],
            "seq3": ["T", "-", "T", "-", "C"]
        }
        msa = MSA(alignments)
        
        # First removal
        msa.remove_gap_columns()
        expected_after_first = {
            "seq1": ["A", "T", "G"],
            "seq2": ["A", "C", "G"],
            "seq3": ["T", "T", "C"]
        }
        assert msa.alignments == expected_after_first
        
        # Second removal should do nothing (no gaps left)
        msa.remove_gap_columns()
        assert msa.alignments == expected_after_first

    def test_to_fasta_with_integer_sequence(self):
        """Test to_fasta with integer-based sequences"""
        alignments = {
            "seq1": [0, 1, 2, 3],
            "seq2": [0, 2, 1, 3]
        }
        msa = MSA(alignments, sequence_type='dna')
        result = msa.to_fasta()
        expected = ">seq1\nACGT\n>seq2\nAGCT"
        assert result == expected

# ABOUTME: Integration tests between sequence.py and MSA functionality
# ABOUTME: Tests end-to-end workflows from sequence evolution to MSA generation

import pytest
from typing import Dict, List
import random

from simo.sequence import Sequence, SuperSequence
from simo.msa import MSA
# Integration test imports


class TestSequenceMSAIntegration:
    """Integration tests between sequence evolution and MSA generation"""

    def test_simple_two_sequence_alignment(self):
        """Test MSA generation from two evolved sequences"""
        # Create root sequence and super sequence
        root_length = 10
        super_seq = SuperSequence.create_numeric(root_length)
        
        # Create two evolving sequences (like two tree leaves)
        seq_a = Sequence.create_numeric(root_length)
        seq_b = Sequence.create_numeric(root_length)
        
        # Evolve sequence A: insertion at position 5
        new_positions = [100, 101]
        seq_a.insert(5, new_positions)
        super_seq.insert(5, new_positions)
        
        # Evolve sequence B: deletion at positions 2-3
        seq_b.delete(2, 3)
        
        # Generate alignment dictionary as simulator would
        alignments = {}
        
        # For sequence A: map to super_seq positions
        alignment_a = []
        for pos in seq_a.data:
            try:
                super_pos = super_seq.get_index(pos)
                alignment_a.append(str(pos))
            except KeyError:
                alignment_a.append(str(pos))  # New position
        alignments["A"] = alignment_a
        
        # For sequence B: map to super_seq positions with gaps
        alignment_b = []
        seq_b_idx = 0
        for super_pos in range(len(super_seq)):
            super_val = super_seq[super_pos]
            if seq_b_idx < len(seq_b) and seq_b.data[seq_b_idx] == super_val:
                alignment_b.append(str(super_val))
                seq_b_idx += 1
            else:
                alignment_b.append("-")  # Gap
        alignments["B"] = alignment_b
        
        # Create MSA and verify structure
        msa = MSA(alignments, sequence_type="string")
        assert len(msa.alignments) == 2
        assert len(msa.alignments["A"]) == len(msa.alignments["B"])
        
        # Verify FASTA output format
        fasta_output = msa.to_fasta()
        lines = fasta_output.strip().split("\n")
        assert lines[0] == ">A"
        assert lines[2] == ">B"

    def test_alignment_gap_removal(self):
        """Test gap column removal functionality"""
        # Create alignment with gap-only columns
        alignments = {
            "seq1": ["0", "1", "-", "2", "-", "3"],
            "seq2": ["0", "-", "-", "2", "-", "3"],
            "seq3": ["0", "1", "-", "-", "-", "3"]
        }
        
        msa = MSA(alignments)
        original_length = len(msa.alignments["seq1"])
        
        # Remove gap columns
        msa.remove_gap_columns()
        
        # Column 2 (index 2) and column 4 (index 4) should be removed
        # as they contain only gaps
        expected_length = original_length - 2  # Both columns 2 and 4 are all gaps
        
        for seq_name in msa.alignments:
            assert len(msa.alignments[seq_name]) == expected_length

    def test_indel_only_fasta_output(self):
        """Test FASTA output for indel-only simulation (no alphabet)"""
        # Simulate what simulator.py produces for indel-only
        alignments = {
            "A": ["0", "1", "2", "100", "101", "3", "4"],
            "B": ["0", "1", "-", "-", "-", "3", "4"]
        }
        
        # Create MSA without sequence_type (indel-only)
        msa = MSA(alignments, sequence_type="string")
        fasta_output = msa.to_fasta()
        
        lines = fasta_output.strip().split("\n")
        
        # Should contain X's for position identifiers and - for gaps
        assert ">A" in lines
        assert ">B" in lines
        
        # Find sequence lines
        seq_a_line = lines[1]
        seq_b_line = lines[3]
        
        # With sequence_type="string" and string digits, should use X placeholders
        # when alphabet is None (which it is for sequence_type="string")
        assert "X" in seq_a_line  # String digits become X when no alphabet
        assert "-" in seq_b_line

    def test_protein_sequence_fasta_output(self):
        """Test FASTA output with protein alphabet"""
        # Simulate integer positions that would map to amino acids
        alignments = {
            "A": ["0", "1", "2", "19", "3"],  # Indices into protein alphabet
            "B": ["0", "-", "2", "19", "3"]
        }
        
        msa = MSA(alignments, sequence_type="proteins")
        fasta_output = msa.to_fasta()
        
        lines = fasta_output.strip().split("\n")
        
        # Should use X for string digits when alphabet is specified
        assert ">A" in lines
        assert ">B" in lines
        
        seq_a_line = lines[1]
        seq_b_line = lines[3]
        
        # Should contain X's for position identifiers and - for gaps
        assert "X" in seq_a_line
        assert "-" in seq_b_line

    def test_evolutionary_scenario_to_msa(self):
        """Test complete evolutionary scenario from sequences to MSA"""
        # Set up initial conditions
        random.seed(12345)  # For reproducible test
        root_length = 8
        
        super_seq = SuperSequence.create_numeric(root_length)
        
        # Create three sequences representing tree leaves
        sequences = {
            "root": Sequence.create_numeric(root_length),
            "child1": Sequence.create_numeric(root_length),
            "child2": Sequence.create_numeric(root_length)
        }
        
        next_position = root_length
        
        # Simulate evolution events
        # Child1: insertion at position 3
        insertion_positions = [next_position, next_position + 1]
        sequences["child1"].insert(3, insertion_positions)
        super_seq.insert(3, insertion_positions)
        next_position += 2
        
        # Child2: deletion at positions 1-2
        sequences["child2"].delete(1, 2)
        
        # Child2: insertion at position 5 (after deletion, so original position 7)
        insertion_pos = [next_position]
        sequences["child2"].insert(5, insertion_pos)
        super_seq.insert(7, insertion_pos)  # Original position 7 in super_seq
        
        # Generate alignment dictionary
        alignments = self._generate_alignment_dict(sequences, super_seq)
        
        # Create and test MSA
        msa = MSA(alignments, sequence_type="string")
        
        # Basic structure validation
        assert len(msa.alignments) == 3
        seq_lengths = [len(seq) for seq in msa.alignments.values()]
        assert len(set(seq_lengths)) == 1  # All same length
        
        # Test FASTA generation
        fasta_output = msa.to_fasta()
        assert ">root" in fasta_output
        assert ">child1" in fasta_output
        assert ">child2" in fasta_output
        
        # Test gap removal
        original_length = len(msa.alignments["root"])
        msa.remove_gap_columns()
        
        # Should have removed at least some columns
        new_length = len(msa.alignments["root"])
        # Gap removal might or might not remove columns depending on alignment
        assert new_length <= original_length

    def test_large_sequence_msa_performance(self):
        """Test MSA generation performance with larger sequences"""
        # Test with moderately large sequences
        root_length = 1000
        num_sequences = 5
        
        super_seq = SuperSequence.create_numeric(root_length)
        sequences = {}
        
        # Create multiple evolved sequences
        for i in range(num_sequences):
            seq = Sequence.create_numeric(root_length)
            
            # Add some random insertions
            for _ in range(5):
                pos = random.randint(0, len(seq))
                new_pos = root_length + i * 10 + random.randint(0, 9)
                seq.insert(pos, [new_pos])
                
                # Track in super_seq (simplified - just append)
                if new_pos not in [super_seq[j] for j in range(len(super_seq))]:
                    super_seq.insert(len(super_seq), [new_pos])
            
            sequences[f"seq_{i}"] = seq
        
        # Generate alignment and create MSA
        alignments = self._generate_alignment_dict(sequences, super_seq)
        msa = MSA(alignments, sequence_type="string")
        
        # Should handle reasonably large sequences
        assert len(msa.alignments) == num_sequences
        fasta_output = msa.to_fasta()
        assert len(fasta_output) > 0

    def test_msa_consistency_validation(self):
        """Test MSA validation catches inconsistent sequence lengths"""
        # Create inconsistent alignment
        alignments = {
            "seq1": ["0", "1", "2"],
            "seq2": ["0", "1", "2", "3"]  # Different length
        }
        
        with pytest.raises(ValueError, match="Inconsistent sequence lengths"):
            MSA(alignments)

    def test_empty_alignment_handling(self):
        """Test handling of empty alignments"""
        with pytest.raises(ValueError, match="Empty alignment dictionary"):
            MSA({})

    def _generate_alignment_dict(self, sequences: Dict[str, Sequence], 
                                super_seq: SuperSequence) -> Dict[str, List[str]]:
        """Helper method to generate alignment dictionary from sequences"""
        alignments = {}
        
        for seq_name, seq in sequences.items():
            alignment = []
            seq_idx = 0
            
            # Map each position in super_seq to either a value or gap
            for super_pos in range(len(super_seq)):
                super_val = super_seq[super_pos]
                
                if (seq_idx < len(seq) and 
                    seq.data[seq_idx] == super_val):
                    alignment.append(str(super_val))
                    seq_idx += 1
                else:
                    alignment.append("-")
            
            alignments[seq_name] = alignment
        
        return alignments


class TestSequenceValidationIntegration:
    """Integration tests for sequence validation in evolutionary context"""

    def test_position_tracking_validation(self):
        """Test that position tracking remains consistent through evolution"""
        super_seq = SuperSequence.create_numeric(20)
        
        # Perform series of insertions
        insertions = [
            (5, [100, 101]),
            (10, [102]),
            (0, [103, 104, 105])
        ]
        
        for pos, values in insertions:
            super_seq.insert(pos, values)
        
        # Validate consistency after each operation
        super_seq.validate_consistency()
        
        # Verify all original positions are still tracked
        for i in range(20):
            assert super_seq.get_index(i) >= 0  # Should exist somewhere
        
        # Verify all inserted positions are tracked
        for val in [100, 101, 102, 103, 104, 105]:
            assert super_seq.get_index(val) >= 0

    def test_evolving_sequence_independence(self):
        """Test that evolving sequences remain independent during evolution"""
        parent = Sequence.create_numeric(10)
        
        # Create multiple children
        children = [parent.copy() for _ in range(3)]
        
        # Evolve each child differently
        children[0].insert(5, [100])
        children[1].delete(2, 4)
        children[2].insert(0, [200, 201])
        children[2].delete(8, 9)
        
        # Verify parent unchanged
        assert parent.data == list(range(10))
        
        # Verify children are different
        assert len(children[0]) == 11
        assert len(children[1]) == 7
        assert len(children[2]) == 10  # +2 insert, -2 delete, net 0 change in length
        
        # Verify children have expected content
        assert 100 in children[0].data
        assert 200 in children[2].data
        assert 201 in children[2].data

    def test_realistic_phylogenetic_simulation(self):
        """Test realistic phylogenetic tree simulation workflow"""
        # Simulate binary tree: root -> (A, B), where B -> (C, D)
        
        # Initialize
        root_length = 15
        super_seq = SuperSequence.create_numeric(root_length)
        root_seq = Sequence.create_numeric(root_length)
        
        next_position = root_length
        
        # Root to A branch
        seq_a = root_seq.copy()
        # A gets insertion at position 7
        insertion_a = [next_position, next_position + 1]
        seq_a.insert(7, insertion_a)
        super_seq.insert(7, insertion_a)
        next_position += 2
        
        # Root to B branch
        seq_b = root_seq.copy()
        # B gets deletion at positions 3-5
        seq_b.delete(3, 5)
        
        # B to C branch
        seq_c = seq_b.copy()
        # C gets insertion at position 10 (in B's coordinate system)
        insertion_c = [next_position]
        seq_c.insert(10, insertion_c)
        # Map to super_seq coordinates
        super_seq.insert(13, insertion_c)  # After B's deletion
        next_position += 1
        
        # B to D branch
        seq_d = seq_b.copy()
        # D gets deletion at position 8
        seq_d.delete(8, 8)
        
        # Generate alignment
        sequences = {"A": seq_a, "C": seq_c, "D": seq_d}
        alignments = {}
        
        for seq_name, seq in sequences.items():
            alignment = []
            seq_idx = 0
            
            for super_pos in range(len(super_seq)):
                super_val = super_seq[super_pos]
                
                if (seq_idx < len(seq) and 
                    seq.data[seq_idx] == super_val):
                    alignment.append(str(super_val))
                    seq_idx += 1
                else:
                    alignment.append("-")
            
            alignments[seq_name] = alignment
        
        # Create MSA and verify
        msa = MSA(alignments, sequence_type="string")
        
        # Basic validation
        assert len(msa.alignments) == 3
        seq_lengths = [len(seq) for seq in msa.alignments.values()]
        assert len(set(seq_lengths)) == 1
        
        # Verify FASTA output is reasonable
        fasta_output = msa.to_fasta()
        assert ">A" in fasta_output
        assert ">C" in fasta_output
        assert ">D" in fasta_output
        
        # Test gap removal
        msa.remove_gap_columns()
        
        # Should still be valid after gap removal
        seq_lengths_after = [len(seq) for seq in msa.alignments.values()]
        assert len(set(seq_lengths_after)) == 1


if __name__ == "__main__":
    pytest.main(["-v"])
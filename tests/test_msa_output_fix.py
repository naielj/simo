from simo.msa import MSA

def test_msa_to_fasta_with_integer_sequences():
    """Test FASTA output with integer sequences shows placeholders"""
    alignments = {
        'A': [0, 1, '-', 2, 3],
        'B': [0, '-', '-', 2, 4]
    }
    msa = MSA(alignments, sequence_type='string')
    fasta = msa.to_fasta()

    lines = fasta.strip().split('\n')
    headers = [l for l in lines if l.startswith('>')]
    seqs = {lines[i].lstrip('>'): lines[i + 1] for i in range(0, len(lines), 2)}

    assert '>A' in headers and '>B' in headers
    # Integer positions render as 'X', gaps as '-'
    assert set(seqs['A']) <= {'X', '-'}
    assert set(seqs['B']) <= {'X', '-'}
    assert seqs['A'].count('-') == 1
    assert seqs['B'].count('-') == 2

def test_msa_to_fasta_with_protein_strings():
    """Test FASTA output with protein strings"""
    alignments = {
        'A': ['A', 'R', '-', 'N', 'D'],
        'B': ['A', '-', '-', 'N', 'C']
    }
    msa = MSA(alignments, sequence_type='protein')
    fasta = msa.to_fasta()

    lines = fasta.strip().split('\n')
    seqs = {lines[i].lstrip('>'): lines[i + 1] for i in range(0, len(lines), 2)}

    valid_chars = set('ARNDCQEGHILKMFPSTWYV-')
    assert set(seqs['A']) <= valid_chars
    assert set(seqs['B']) <= valid_chars
    assert seqs['A'].count('-') == 1
    assert seqs['B'].count('-') == 2

def test_msa_to_fasta_with_dna_integers():
    """Test FASTA output with DNA integer sequences"""
    alignments = {
        'A': [0, 1, '-', 2, 3],  # A, C, -, G, T
        'B': [0, '-', '-', 2, 1]  # A, -, -, G, C
    }
    msa = MSA(alignments, sequence_type='dna')
    fasta = msa.to_fasta()

    lines = fasta.strip().split('\n')
    seqs = {lines[i].lstrip('>'): lines[i + 1] for i in range(0, len(lines), 2)}

    valid_chars = set('ACGT-')
    assert set(seqs['A']) <= valid_chars
    assert set(seqs['B']) <= valid_chars
    assert seqs['A'].count('-') == 1
    assert seqs['B'].count('-') == 2

def test_msa_to_fasta_mixed_types():
    """Test FASTA output handles mixed integer/string types"""
    alignments = {
        'A': [0, 1, '-', 'X', 3],
        'B': ['Y', '-', '-', 2, 4]
    }
    msa = MSA(alignments, sequence_type='string')
    fasta = msa.to_fasta()

    lines = fasta.strip().split('\n')
    headers = [l for l in lines if l.startswith('>')]
    assert '>A' in headers
    assert '>B' in headers

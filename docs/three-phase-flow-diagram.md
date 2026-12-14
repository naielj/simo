# SIMO three-phase simulation flow (Mermaid)

```mermaid
flowchart TD
  cfg["SimulationConfig"]
  sim_init["Simulator.__init__<br/>parse Newick to base_tree<br/>master_rng<br/>init phase collaborators"]
  state["Simulator._init_simulation_state#40;i#41;<br/>tree = deep_copy#40;base_tree#41;<br/>super_sequence = SuperSequence #40;global position IDs#41;<br/>tree.root.sequence = super_sequence.copy#40;#41;<br/>evolver = SequenceEvolver#40;sim_rng#41;"]

  cfg --> sim_init --> state

  subgraph P1["Phase 1: indels #40;global position IDs#41;"]
    direction TD
    p1_sim["IndelPhase.simulate_tree#40;tree, super_sequence, evolver#41;<br/>traverses tree; mutates Node.sequence"]
    p1_evolve["SequenceEvolver.evolve_branch#40;parent_seq, branch_length, super_sequence#41;<br/>Gillespie loop over insertion/deletion events"]
    p1_insert["Insertion event<br/>allocate new global IDs<br/>insert into branch seq and super_sequence"]
    p1_delete["Deletion event<br/>delete from branch seq only<br/>super_sequence never shrinks"]
    p1_align["IndelPhase.generate_alignment_dict#40;tree, super_sequence#41;<br/>output: mapping name to list#91;str#93;<br/>each column is pos_id string or '-'"]
    p1_mask["IndelPhase.generate_indel_placeholder_dict#40;alignment_dict#41;<br/>output: mapping name to str<br/>X = present, - = gap"]

    p1_sim --> p1_evolve
    p1_evolve -.-> p1_insert
    p1_evolve -.-> p1_delete
    p1_sim --> p1_align --> p1_mask
  end

  subgraph P2["Phase 2: substitutions #40;letters only#41;"]
    direction TD
    p2_run["SubstitutionPhase.run#40;indel_placeholder_dict, tree#41;<br/>L = alignment length<br/>root indices sampled #40;length L#41;"]
    p2_evolve["SubstitutionEvolver.evolve_branch#40;#41;<br/>matrix or gillespie<br/>optional gamma rate variation"]
    p2_out["substitution_msa<br/>output: mapping name to str<br/>letters only, length L"]

    p2_run --> p2_evolve --> p2_out
  end

  subgraph P3["Phase 3: merge mask + letters"]
    direction TD
    p3_merge["SequenceMerger.merge_indel_and_substitution_msas#40;#41;<br/>- stays -<br/>X replaced by substitution letter"]
    p3_validate["SequenceMerger.validate_merged_msa#40;#41;<br/>chars must be in alphabet plus '-'"]
    p3_out["combined_msa<br/>output: mapping name to str<br/>letters + '-', length L"]

    p3_merge --> p3_validate --> p3_out
  end

  state --> p1_sim
  p1_mask --> p2_run
  p2_out --> p3_merge

  subgraph OUT["MSA + FASTA + I/O"]
    direction TD
    msa["MSA.from_dict#40;combined_msa, sequence_type#41;<br/>alignments initially stored as strings"]
    gap["MSA.remove_gap_columns#40;#41;<br/>removes all-gap columns"]
    fasta["MSA.to_fasta#40;#41; or MSA.to_fasta_chunks#40;#41;"]
    write["alignment_io.write_msa#40;#41;<br/>mode: OutputMode #40;SPLIT | AGGREGATE | NONE#41;"]
    io["atomic_write or aggregated_writer"]

    msa --> gap --> fasta --> write --> io
  end

  p3_out --> msa
```

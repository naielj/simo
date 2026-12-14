# Super Sequence Example

We now want to have the pairwise alignment between the original sequence and the sequence after experiencing indel events. That is the "true alignment".

To this end, we always store the initial sequence as a list of string representing numbers.
For example, when we have 11 characters we store it as `['0', '1', … ,'10']`.

We also store a something that is called **super sequence**.
This super sequence too is initiated to be the same as the starting sequence.

The initial sequence can experience multiple deletion and insertion events.
Depending on the event type, we update the sequence, and only in the case of insertions, we also update the "super sequence".
The super sequence is critical for our ability to reconstruct the true alignment based on the sequences that are derived from the initial sequence.

## Insertions

We update both the super sequence and the resulting sequence. Consider an initial sequence as:
`['0', '1', '2', '3', …,  '10']`

Assume an insertion of two characters after position 2. The new characters are given numbers 11, and 12. The resulting sequence is:
`['0', '1', '2' ,'11', '12', '3', …,  '10']`

The resulting super sequence is the same: `['0', '1', '2', ,'11', '12', '3', …,  '10']`.
We keep an index which is the highest character inserted so far (which is in this case 12).
Future insertions will be given number 13, 14, etc.

## Deletions

Assume that this resulting sequence now experienced a deletion event, which erased positions 1, 2, and 11. In the case of deletions, we do not update the super sequence. The resulting sequences are thus:

```
Current sequence: ['0', '12', '3', …,  '10']
Super sequence:   ['0', '1', '2', ,'11', '12', '3', …,  '10']
```

Consider now a new insertion of two characters between position '0' and '12'. Following the same logic as above, we get:

```
Current sequence: ['0', '13', '14', '12', '3', …,  '10']
Super sequence:   ['0', '13', '14' '1', '2', ,'11', '12', '3', …,  '10']
```

Note that we also updated the super sequence, and there was somehow an arbitrary decision to place in the super sequence the newly inserted element to be adjacent to zero.

## True Alignment Reconstruction

We now want to know the true alignment. Note that the current sequence will always be a substring of the super sequence and the order of elements in the current sequence follow the order of the super sequence.

To find the true alignment we just loop of the super sequence, and for each element, if it is found in the current sequence we write the number and if it is not we write the `-` character.

In our case:

```
Super sequence:   ['0', '13', '14', '1', '2', '11', '12', '3', …,  '10']
Current sequence: ['0', '13', '14', '-', '-',   '-',  '12', '3', …,  '10']
Initial sequence: ['0', '-'   , '-',  '1', '2', '-',   '-',  '3', …,   '10']
```

If we just denote a character as X and a gap as `–` the alignment between the initial sequence and the final sequence would be:

```
Initial: X - - X X - - X X X X X X X X 
Final:   X X X - - - X X X X X X X X X
```

Note that in the alignment we have a column of `-`, which reflect a position that was inserted during evolution but deleted from the resulting sequence. In some cases, we would like to remove gap-only columns from the true alignment. Which is what we do in SIMO.

Note that the example above shows the arrays containing strings, but simo currently uses integers, for efficiency.

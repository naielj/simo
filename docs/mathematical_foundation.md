# Mathematical Foundation

SIMO's simulation algorithms are grounded in well-established mathematical models from evolutionary biology and stochastic processes. This document details the mathematical foundations underlying SIMO's core algorithms.

## Overview

SIMO combines three key mathematical frameworks:

1. **Gillespie Algorithm** - Stochastic simulation of evolutionary events
2. **Zipf Distributions** - Modeling indel length distributions
3. **Continuous-time Markov Chains** - Amino acid substitution processes

## Gillespie Algorithm for Evolutionary Events

### Background

The Gillespie algorithm (Gillespie, 1977) provides an exact method for simulating stochastic systems with multiple competing processes. In evolutionary contexts, it models the timing and type of evolutionary events along phylogenetic branches.

### Mathematical Framework

For a branch of evolutionary time $t$ with competing processes having rates $\lambda_1, \lambda_2, \ldots, \lambda_n$:

**Total rate**:

$$\lambda_{\text{total}} = \sum_i \lambda_i$$

**Time to next event**:

$$\tau \sim \text{Exponential}(\lambda_{\text{total}})$$

$$\tau = -\frac{\ln(U_1)}{\lambda_{\text{total}}}, \quad U_1 \sim \text{Uniform}(0,1)$$

**Event selection probability**:

$$P(\text{event } i) = \frac{\lambda_i}{\lambda_{\text{total}}}$$

### SIMO Implementation

In SIMO, we model two competing processes:
- **Insertions** with rate $\lambda_i$
- **Deletions** with rate $\lambda_d$

#### Algorithm Steps

1. **Initialize**: Start with ancestral sequence at branch root
2. **Sample event time**: $\tau = -\ln(U)/\lambda_{\text{total}}$ where $\lambda_{\text{total}} = \lambda_i + \lambda_d$
3. **Check termination**: If $\text{current\_time} + \tau \geq \text{branch\_length}$, stop
4. **Select event type**:
   - Insertion if $U_2 < \lambda_i / \lambda_{\text{total}}$
   - Deletion otherwise
5. **Apply event**: Modify sequence according to event type and sampled length
6. **Update time**: $\text{current\_time} \mathrel{+}= \tau$ and repeat from step 2

#### Mathematical Properties

**Expected number of events**:

$$E[N_{\text{events}}] = \lambda_{\text{total}} \times \text{branch\_length}$$

**Event type probabilities**:

$$P(\text{insertion}) = \frac{\lambda_i}{\lambda_i + \lambda_d}$$

$$P(\text{deletion}) = \frac{\lambda_d}{\lambda_i + \lambda_d}$$

**Inter-event time distribution**:

$$P(\tau > t) = \exp(-\lambda_{\text{total}} \times t)$$

## Zipf Distribution for Indel Lengths

### Empirical Motivation

Empirical studies of indel events in real sequences show that indel lengths follow approximately power-law (Zipf) distributions, with most indels being short and longer indels becoming exponentially rarer.

### Mathematical Definition

The **discrete Zipf distribution** with parameter $\alpha$ is defined as:

$$P(X = k) = \frac{k^{-\alpha}}{\zeta(\alpha, k_{\max})}$$

Where:
- $k \in \{1, 2, \ldots, k_{\max}\}$ is the indel length
- $\alpha > 1$ is the shape parameter
- $\zeta(\alpha, k_{\max})$ is the **truncated Riemann zeta function**:

$$\zeta(\alpha, k_{\max}) = \sum_{k=1}^{k_{\max}} k^{-\alpha}$$

### Parameter Interpretation

- $\alpha = 1.5$: Very heavy tail, many long indels
- $\alpha = 2.0$: Moderate tail, balanced distribution
- $\alpha = 2.5$: Light tail, mostly short indels

### Sampling Algorithm

SIMO uses **rejection sampling** with an inverse transform method:

```python
def sample_zipf(alpha: float, truncation: int) -> int:
    while True:
        u = random()
        k = int(u**(-1/(alpha-1)))
        if k <= truncation and k >= 1:
            return k
```

#### Mathematical Justification

This method exploits the relationship:

$$F^{-1}(u) \approx u^{-1/(\alpha - 1)}$$

where $F^{-1}$ is the inverse CDF of the continuous power law distribution. The rejection step ensures we stay within the discrete truncated range.

#### Performance Analysis

**Expected rejection rate**:

$$R(\alpha, k_{\max}) = 1 - \frac{\zeta(\alpha, k_{\max})}{\zeta(\alpha)}$$

For typical parameters ($\alpha = 2.0$, $k_{\max} = 50$), rejection rate $\approx 0.02$, making this method highly efficient.

## Substitution Models

### Continuous-Time Markov Chains

Amino acid substitution is modeled as a **continuous-time Markov chain** over the 20-amino-acid alphabet.

#### Rate Matrix

The **instantaneous rate matrix** $Q$ has dimensions $20 \times 20$ where:
- $Q_{ij}$ = rate of substitution from amino acid $i$ to $j$ ($i \neq j$)
- $Q_{ii} = -\sum_{j \neq i} Q_{ij}$ (rows sum to zero)

#### Transition Probabilities

The **transition probability matrix** $P(t)$ over time $t$ is given by:

$$P(t) = \exp(Q \cdot t)$$

Each element $P_{ij}(t)$ represents the probability that amino acid $i$ has become amino acid $j$ after time $t$.

### JTT Model

The **Jones-Taylor-Thornton (JTT) model** (Jones et al., 1992) is derived from empirical analysis of protein sequence alignments.

#### Rate Matrix Construction

1. **Empirical exchange matrix**: $S_{ij}$ represents observed substitution frequencies
2. **Stationary frequencies**: $\pi_i$ represents equilibrium amino acid frequencies
3. **Rate matrix**: $Q_{ij} = S_{ij} \times \pi_j$ for $i \neq j$

#### Normalization

The rate matrix is scaled so that the average rate is 1.0:

$$\sum_i \pi_i \cdot (-Q_{ii}) = 1.0$$

### Matrix Exponentiation

#### Eigendecomposition Method

For computational efficiency, $P(t) = \exp(Qt)$ is computed using eigendecomposition:

1. **Decompose**: $Q = U \Lambda U^{-1}$ where $\Lambda$ is diagonal matrix of eigenvalues
2. **Exponentiate**: $P(t) = U \exp(\Lambda t) U^{-1}$
3. **Result**: $\exp(\Lambda t)$ is diagonal matrix with elements $\exp(\lambda_i t)$

#### Numerical Stability

For very small $t$, we use Taylor series expansion:

$$P(t) \approx I + Qt + \frac{(Qt)^2}{2!} + \frac{(Qt)^3}{3!} + \cdots$$

For large $t$, eigendecomposition provides better numerical stability.

## Substitution Algorithms

### Matrix-Based Algorithm

**Direct application** of transition probabilities:

1. For each position in sequence
2. Sample new amino acid from $P(t)[\text{current\_aa}, :]$
3. Replace if different from current amino acid

**Time complexity**: $O(L \times A^2)$ where $L$ = sequence length, $A$ = alphabet size

### Gillespie-Based Algorithm

**Event-driven simulation** using instantaneous rates:

1. For each position, compute waiting time to substitution: $\tau_i = -\ln(U) / (-Q_{ii})$
2. Find position with minimum $\tau_i$
3. If $\tau_{\min} < \text{branch\_length}$, apply substitution and continue
4. Sample replacement amino acid from $Q_{i,:}$ distribution

**Time complexity**: $O(E \times A)$ where $E$ = number of substitution events

### Algorithm Selection

**Matrix method** preferred when:
- Branch lengths are moderate (0.01 - 1.0)
- Sequences are short-to-moderate length
- Multiple sequences evolved along same branch

**Gillespie method** preferred when:
- Branch lengths are very short or very long
- Sequences are very long
- High precision required for event timing

## Position Tracking Mathematics

### Integer-Based Homology

SIMO uses **integer position identifiers** to maintain homology relationships:

- **Original positions**: $\{0, 1, 2, \ldots, L-1\}$ for root sequence of length $L$
- **Inserted positions**: $\{L, L+1, L+2, \ldots\}$ assigned sequentially
- **Position space**: Unbounded integers $\mathbb{Z}_{\geq 0}$

### Homology Preservation

**Homology relation**: Two positions are homologous if they share the same integer identifier across all sequences in the phylogeny.

**Transitivity**: If position $i$ in sequence A is homologous to position $i$ in sequence B, and sequence B to sequence C, then A and C positions are homologous.

### SuperSequence Mathematics

The **SuperSequence** $S$ maintains the complete evolutionary history:

**Properties**:
- **Monotonic growth**: $|S(t_1)| \leq |S(t_2)|$ for $t_1 < t_2$
- **Position uniqueness**: Each integer appears at most once in $S$
- **Complete record**: Every position that existed during evolution appears in $S$

**Operations**:
- **Query**: $\text{index}(v)$ returns position of value $v$ in $O(1)$ time
- **Append**: $\text{append}(v)$ adds new positions in $O(k)$ time for $k$ new positions

### Alignment Algorithm Mathematics

**Sequence-to-SuperSequence mapping**:

For leaf sequence $L = [l_1, l_2, \ldots, l_m]$ and SuperSequence $S = [s_1, s_2, \ldots, s_n]$:

$$\text{Alignment}[i] = \begin{cases} l_j & \text{if } \exists\, j : l_j = s_i \text{ and } j = \text{next\_match\_index} \\ \text{"-"} & \text{otherwise} \end{cases}$$

**Time complexity**: $O(n + m)$ where $n = |S|$, $m = |L|$

**Space complexity**: $O(n)$ for alignment output

## Statistical Properties

### Expected Sequence Length

After evolution along branch of length $t$:

$$E[L_{\text{final}}] = L_{\text{initial}} \times \exp\bigl((\lambda_i - \lambda_d) \times t\bigr)$$

**Growth conditions**:
- $\lambda_i > \lambda_d$: Expected sequence growth
- $\lambda_i = \lambda_d$: Expected length conservation
- $\lambda_i < \lambda_d$: Expected sequence shrinkage

### Indel Event Distribution

**Expected number of insertions**: $E[N_{\text{ins}}] = \lambda_i \times t$

**Expected number of deletions**: $E[N_{\text{del}}] = \lambda_d \times t$

**Total indel events**: $E[N_{\text{total}}] = (\lambda_i + \lambda_d) \times t$

### Sequence Divergence

**Indel divergence** between sequences A and B:

$$d_{\text{indel}} = \frac{\text{positions unique to A} + \text{positions unique to B}}{\text{total alignment length}}$$

**Substitution divergence** (JTT distance):

$$d_{\text{subs}} = -\ln(P_{\text{identity}}) \text{ using JTT model}$$

## Validation and Verification

### Theoretical Checks

1. **Rate conservation**: Verify $\sum_j Q_{ij} = 0$ for all $i$
2. **Probability conservation**: Verify $\sum_j P_{ij}(t) = 1$ for all $i, t$
3. **Detailed balance**: Check $\pi_i Q_{ij} = \pi_j Q_{ji}$ for reversible models

### Simulation Validation

1. **Event timing**: Verify inter-event times follow exponential distribution
2. **Event ratios**: Check insertion/deletion ratios match specified parameters
3. **Length distribution**: Validate indel lengths follow specified Zipf distribution
4. **Substitution rates**: Verify amino acid substitution frequencies match model predictions

### Convergence Properties

**Law of Large Numbers**: As simulation length increases, observed event rates converge to theoretical rates.

**Central Limit Theorem**: Distribution of event counts approaches normality for large branch lengths.

## References

1. Gillespie, D.T. (1977). Exact stochastic simulation of coupled chemical reactions. *Journal of Physical Chemistry*, 81(25), 2340-2361.

2. Jones, D.T., Taylor, W.R., & Thornton, J.M. (1992). The rapid generation of mutation data matrices from protein sequences. *Computer Applications in the Biosciences*, 8(3), 275-282.

3. Rivas, E., & Eddy, S.R. (2008). Probabilistic phylogenetic inference with insertions and deletions. *PLoS Computational Biology*, 4(9), e1000172.

4. Thorne, J.L., Kishino, H., & Felsenstein, J. (1991). An evolutionary model for maximum likelihood alignment of DNA sequences. *Journal of Molecular Evolution*, 33(2), 114-124.

5. Yang, Z. (2006). *Computational Molecular Evolution*. Oxford University Press.

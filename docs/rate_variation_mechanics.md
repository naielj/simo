# How Rate Variation Works in SIMO

SIMO supports site-rate variation under the discrete gamma model of Yang (1994): different sites in a sequence are allowed to evolve at different rates, drawn from a discretization of a Gamma distribution. Both supported substitution algorithms — matrix exponentiation and Gillespie — honour the per-site rates without changing the equilibrium of the underlying Markov chain.

The implementation lives in `GammaRateVariation` (`src/simo/rate_variation.py`) and is consumed by `SubstitutionEvolver` (`src/simo/substitution.py`). Configuration is exposed on the CLI as `--gamma-alpha` and `--gamma-categories`.

## Conceptual Pipeline

```mermaid
flowchart LR
    A[--gamma-alpha α<br/>--gamma-categories k] --> B[Discretize gamma into<br/>k equiprobable rate categories<br/>GammaRateVariation]
    B --> C[Assign each site a category<br/>assign_site_categories]
    C --> D[Map indices to multipliers<br/>get_site_rate_multipliers]
    D --> E{Substitution<br/>algorithm}
    E -->|matrix| F[evolve_branch_substitutions_matrix]
    E -->|gillespie| G[evolve_branch_substitutions_gillespie]
    F --> H[Evolved sequence]
    G --> H
```

Site assignment happens once per simulation. The multipliers are then reused on every branch for that simulation.

## Step 1: Discretizing the Gamma Distribution

`GammaRateVariation.__init__()` builds *k* equiprobable rate categories from a continuous Gamma($\alpha$, $\beta$) with $\beta = \alpha$ (so the prior on rates has mean 1). Yang's procedure is:

1. Compute *k* − 1 boundary points so each category covers probability $1/k$. Boundaries come from chi-square percentiles via $z_G(p; \alpha, \beta) = z_{\chi^2}(p; 2\alpha) / (2\beta)$.
2. Compute the conditional mean of each slice using incomplete gamma functions.
3. Rescale so the overall mean equals 1.0. This preserves the meaning of branch length under the model.

For $\alpha = 0.5$ and $k = 4$, the boundaries are $[0.1015, 0.4549, 1.3233]$ and the resulting per-category rate multipliers are:

| Category | Boundary range | Mean rate |
|---:|:---:|---:|
| 0 | $[0,\ 0.1015]$ | 0.0334 |
| 1 | $[0.1015,\ 0.4549]$ | 0.2519 |
| 2 | $[0.4549,\ 1.3233]$ | 0.8203 |
| 3 | $[1.3233,\ \infty)$ | 2.8944 |

Mean across categories: $1.0$ exactly, by construction. These values agree with Yang's published reference within a relative tolerance of $10^{-3}$ (`validate_yang_reference_values()`).

## Step 2: Per-Site Assignment

For a sequence of length $L$, `GammaRateVariation.assign_site_categories()` draws $L$ independent category indices uniformly from $\{0, \ldots, k-1\}$. Each site is then mapped to its rate multiplier by `GammaRateVariation.get_site_rate_multipliers()`.

The per-simulation RNG is threaded through, so the assignment is deterministic for a given seed.

## Step 3: Configuring the Substitution Evolver

`SubstitutionEvolver.set_site_rate_multipliers()` stores the per-site rate array on the evolver and clears any cached rate-specific transition matrices. From this point on, both substitution algorithms apply the per-site rates.

## Step 4A: Matrix Algorithm

`SubstitutionEvolver.evolve_branch_substitutions_matrix()` evolves a sequence over a branch of length $t$ in three stages:

1. **Group sites by rate.** Because there are only $k$ unique rates, all $L$ sites partition into at most $k$ groups.
2. **One transition matrix per unique rate.** For each unique rate $r$, form the effective time $r \cdot t$ and compute $P(t) = \exp(Q \cdot r \cdot t)$. Matrix exponentiation is the dominant cost (cubic in alphabet size), so doing it $k$ times instead of $L$ times is a major speedup.
3. **Sample new amino acids.** For each site, look up its current amino acid, fetch the corresponding row of $P(t)$ for its rate group, and sample the next amino acid using vectorized cumulative-sum sampling.

A cache keyed on the effective time reuses transition matrices across branches when rates and branch lengths repeat. The cache is invalidated when the rate multipliers change.

### Why grouping helps

With $L = 500$ sites and $k = 4$ categories, the algorithm performs $4$ matrix exponentiations per branch instead of $500$. The savings scale with $L/k$ — typically two to three orders of magnitude in practice.

## Step 4B: Gillespie Algorithm

`SubstitutionEvolver.evolve_branch_substitutions_gillespie()` simulates substitutions as a continuous-time Markov chain, advancing one event at a time over the branch.

1. **Per-site exit rates.** For each site, the exit rate is $|Q_{a,a}|$ where $a$ is the site's current amino acid, multiplied by the site's rate multiplier. Slow sites have small exit rates and rarely fire; fast sites fire often.
2. **Sample event times.** The total exit rate $\Lambda = \sum_i \text{exit}_i$ is the rate of an exponential waiting time. The next event arrives after that wait.
3. **Pick the firing site.** Choose one site weighted by its share of $\Lambda$. Faster sites are correspondingly more likely to be chosen.
4. **Choose the new amino acid.** Sample from the row of $Q$ for the firing site's current amino acid (with the diagonal entry removed and the row renormalized). The site-specific multiplier scales every off-diagonal entry equally and therefore cancels out of this conditional distribution.
5. **Update.** Replace the amino acid, recompute that site's exit rate (since the diagonal of $Q$ depends on the new amino acid), and update $\Lambda$. Repeat until the branch length is exhausted.

### Where rate variation enters

Rate multipliers affect *which* site fires (via the exit rates) but not *which amino acid* a firing site jumps to (the multipliers cancel in the conditional). This is the same property that lets Gillespie remain exact under arbitrary site-specific rate scaling.

## Equivalence and Validation

Both algorithms target the same continuous-time Markov chain with per-site rate scaling. For a given branch and per-site rate vector, the matrix algorithm samples the exact endpoint distribution; the Gillespie algorithm samples the exact event sequence. Their leaf distributions agree in expectation; see `docs/gillespie_pijt_equivalence.md` for the equivalence argument.

The discretization itself is validated against Yang (1994):

- Boundaries and category means agree within $10^{-3}$ relative error (`validate_yang_reference_values()`).
- Reproducibility under fixed seed is exercised by the rate-variation integration tests in `tests/`.

## Invariants

- **Mean rate equals 1.** The $k$ category means average to $1$ by construction. This is what lets a branch length retain its meaning of "expected substitutions per site, averaged across the rate distribution."
- **No site changes category mid-simulation.** Site assignment happens once per simulation, not per branch. Across branches of the same simulation the same rate multiplier applies.
- **Disjoint roles for indices and rates.** Category indices are unitless labels; rate multipliers are dimensionless scaling factors on time. The bijection between them is fixed by Step 1.

## Performance Notes

- **Matrix algorithm.** Cost per branch is $O(k \cdot \text{alphabet}^3)$ for exponentiation plus $O(L \cdot \text{alphabet})$ for sampling. Cache hits skip exponentiation entirely. Vectorized cumulative-sum sampling avoids per-site Python loops.
- **Gillespie algorithm.** Cost per branch is proportional to the expected event count, which scales as $t \cdot \langle \text{exit rate} \rangle \cdot L$. Per-site rate scaling is applied as a vector multiply. Diagonal exit rates are precomputed once per evolver.

## Tunable Parameters

| Parameter | Effect |
|---|---|
| $\alpha$ (`--gamma-alpha`) | Smaller $\alpha$ → higher variance across sites (more extreme slow/fast). Larger $\alpha$ → more uniform rates. |
| $k$ (`--gamma-categories`) | Number of discrete categories. $k=4$ is the field standard; $k=8$ or $10$ trade additional cost for closer fidelity to the continuous gamma. |
| Substitution algorithm | Matrix is faster for typical phylogenetic regimes. Gillespie produces explicit event sequences and is preferred for short branches or when event-level statistics are needed. |

## Related Documents

- `docs/mathematical_foundation.md` — derivations for the substitution model and rate scaling.
- `docs/gillespie_pijt_equivalence.md` — equivalence between the two algorithms.
- `docs/substitution_models.md` — extension points for substitution models.

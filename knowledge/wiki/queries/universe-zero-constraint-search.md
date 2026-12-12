---
type: query
title: Universe Zero — Constraint-First Search Protocol
tags: [qm, information, spectral, primes, meta]
related: [fountainhead-hypothesis, absolute-shtukas, multi-sided-bridge-framework, plausibility-register, quantum-information, hilbert-spaces-qm, shtuka-bell-descent-test, foundations-obstruction-map]
status: open
created: 2026-12-09
updated: 2026-12-10
---

# Universe Zero: constraint-first mathematical laboratory

**Question:** Can a minimal deterministic relational structure, without supplying physical spacetime or quantum amplitudes, derive quantum-compatible contextual correlations and operational locality from a common principle? This is a proposed protocol, not a completed experiment. Keep separate from closed SM flavor mechanism research.

[[shtuka-bell-descent-test]] records worked finite PR, CHSH and Peres–Mermin controls relevant to UZ-01 and UZ-08. The planned reusable benchmark suite and multipartite composition checks remain open. [[foundations-obstruction-map]] covers the separate questions of provability and decidability.

The [[finite-hecke-composition-test]] checks an arithmetic realization candidate against CHSH, multipartite Mermin witnesses, and the restriction of preparations across party counts.

## Assumption ledger

Specify grammar, semantics, allowed transformations, composition and measure before testing. Record supplied vs derived properties: grading, dimension, metric, locality, probabilities, contextual dependence, positivity, update order. All satisfying configurations can define a static structure; uniform counting weights are an experimental measure, not a derivation of physical probability or of single experienced outcomes. Shared origin alone does not imply statistical dependence. Finite exhaustiveness means within declared grammar/bounds, not all mathematics.

## Constraint map

| Benchmark | Exclusion / target | Candidate departure or mechanism |
|---|---|---|
| Bell / CHSH | Local factorization + measurement independence imply abs(S) ≤ 2 | Nonlocal contextual dynamics or explicit setting dependence |
| Fine | Compatible CHSH marginals fit a joint distribution iff all CHSH inequalities hold | Context-specific distributions |
| GHZ | Local predetermined responses cannot satisfy perfect parity relations | Nonlocal/global contextual structure |
| Kochen–Specker / Peres–Mermin | No noncontextual assignment respecting compatible functional relations | Contextuality / noncommutative algebra |
| PBR | Distinct pure states have disjoint ontic support under preparation independence and ontological-model assumptions | Ontic wavefunction or justified preparation dependence |
| Leggett–Garg | Macrorealism plus noninvasive measurability constrain temporal correlations | Disturbance or contextual histories |
| No-cloning | Cannot universally perfectly copy arbitrary unknown nonorthogonal states | Restricted transformations |
| Local Friendliness | Universal quantum control, local agency and absolute observed events cannot all hold in the relevant scenario | Explicit observer records; distinguish interpretations |
| No-signaling | Marginals independent of remote setting | Symmetry or commuting subsystem operations |
| Tsirelson | Quantum CHSH bound 2 sqrt(2); no-signaling alone allows 4 | Inner-product geometry or information restrictions |
| Purification | Mixed subsystems can have a pure composite state; reconstruction needs additional axioms | Nonclassical composition |

Bohmian mechanics is a positive deterministic control (nonlocal/contextual, quantum equilibrium). Retrocausal/all-at-once and superdeterministic models can alter measurement independence but need concrete predictive mechanisms. Everett is deterministic global evolution, not a conventional single-outcome hidden-variable model. Relational QM addresses context-dependent facts but is not a deterministic hidden-variable derivation. Wood–Spekkens fine-tuning applies in their classical causal modeling framework; symmetry-protected marginals do not establish faithfulness. Sheaf-theoretic contextuality unifies obstructions, not the origin of Born probabilities.

## Minimal mathematical benchmarks and analytic exclusions

Use P(a,b|x,y) for two binary inputs and two binary outputs. Verify normalization, positivity, all no-signaling equalities and CHSH variants; CHSH alone is not sufficient to characterize quantum realizability. The no-signaling polytope has 16 local deterministic vertices and 8 PR vertices.

1. S_lambda=A0(B0+B1)+A1(B0−B1)=±2 for every local deterministic assignment. Any setting-independent mixture obeys the same bound.
2. Uniform hidden r, a=r, b=r XOR xy gives PR correlations S=4. Bob's hidden response depends on x. Bias the hidden bit and demonstrate signaling. This is a negative quantum control.
3. Hidden local response bits lambda=(A0,A1,B0,B1); weight configurations by w if A_x XOR B_y=xy, otherwise 1. S=4(w−1)/(w+1), with balanced marginals by simultaneous bit-flip symmetry. w=3+2sqrt(2) fits but does not derive the quantum limit. Reject as foundational explanation.
4. Finite uniform counting yields rational probabilities, so it cannot exactly attain irrational 2sqrt(2). Profinite Haar probabilities also remain rational for events determined by a finite quotient, including conditional probabilities with positive conditioning measure. Infinite limits, nonuniform measures and approximation remain possible.
5. Fixed-matrix affine binary constraints M lambda=c(x,y), with affine c, nonempty fibers for all settings, uniform weights and jointly affine output maps cannot violate CHSH. The output parity character is either balanced on every fiber or affine in x,y; the latter has product +1 over four settings. This is restricted, not a theorem for arbitrary setting-dependent matrices or nonlinear responses.
6. Quantum control: singlet E_xy=−u_x·v_y, real unit vectors, and B²=4I−[A0,A1]⊗[B0,B1] for dichotomic observables. Cauchy–Schwarz gives norm ≤2sqrt(2). Supplying vector geometry is not deriving it. Information causality in isotropic box families supplies a related boundary, not a full quantum characterization.

## Bounded plan and stopping rules

| ID | Task | Deliverable / stop |
|---|---|---|
| UZ-01 | Enumerate 16 local strategies, 8 PR variants, 512 Peres–Mermin assignments and 64 GHZ assignments; quantum CHSH control | Exact tables and tests; stop if baseline mismatch |
| UZ-02 | Affine negative control, then quadratic Boolean constraints with fixed grammar and ≤4 hidden bits | Report exact grammar, raw/dedup counts and coverage; stop at declared model/runtime budget |
| UZ-03 | Exact rational marginal and CHSH tests; structural symmetries, setting dependence | Reject empty contexts, signaling and fitted weights; retain post-quantum examples as controls |
| UZ-04 | Groups, central extensions, anticommutation, Clifford-type relations, sheaf obstructions | Same mechanism must generate GHZ and Peres–Mermin relationships without encoding answers |
| UZ-05 | Derive uniform bounds over allowed measurements and compositions; Gram/PSD tests or NPA relaxations | Reject PR-strength models claiming exact quantum theory; one scalar is insufficient |
| UZ-06 | Unchanged composition rules for 3+ subsystems, independently prepared states and held-out contexts | Reject bespoke per-test constraints; test consistency and closure |
| UZ-07 | Compare operational reconstruction axioms: causality, perfect distinguishability, compression, local distinguishability, pure conditioning, purification | Distinguish supplied from derived axioms |
| UZ-08 | Seek arithmetic realization using p-adic/profinite, ax+b algebra or published absolute-shtuka machinery | Explicit maps, independent arithmetic invariant and physical test; no forced prime–particle correspondence |

Initial grammar proposal: conjunctions of at most three nonconstant Boolean polynomial equations of degree at most two over F2 in x,y and up to four hidden bits, with fixed local jointly affine responses. Start with one equation, increase complexity, quotient relabelings only if observable equivalence is preserved. The search space grows combinatorially: declare model/runtime bounds and exact coverage before expanding. All surviving hidden configurations are counted equally per setting as a test measure. Predeclare independent test contexts and avoid fitting target values.

Rank by explanatory compression, not by count of fitted tests. Reject a new parameter for each result; compare complexity to standard quantum theory and known hidden-variable models. A useful negative result eliminates a whole specified family. No requirement that the first finite search yield exact irrational quantum statistics.

## Geometry track — deferred

Known controls: chain, lattice, tree, Heisenberg group, Sierpiński gasket, complete graph, causal-set sample. Separate state graph, within-state relational graph and event graph. Test scheduler/label independence, scale-dependent dimension, robustness, coarse-graining, propagation and eventually relativistic observables. Word-length-preserving relations supply a grading. Defer cosmology, RH matching and emergent randomness until the foundational constraint track makes progress.

## Literature

- Bell: https://doi.org/10.1103/PhysicsPhysiqueFizika.1.195
- Fine: https://doi.org/10.1103/PhysRevLett.48.291
- Abramsky & Brandenburger: https://arxiv.org/abs/1102.0264
- Pusey, Barrett & Rudolph: https://arxiv.org/abs/1111.3328
- Hall: https://doi.org/10.1103/PhysRevLett.105.250404
- Wood & Spekkens: https://doi.org/10.1088/1367-2630/17/3/033002
- Chiribella, D'Ariano & Perinotti: https://doi.org/10.1103/PhysRevA.84.012311
- Information causality: https://arxiv.org/abs/0905.2292
- Wharton & Argaman: https://arxiv.org/abs/1906.04313
- Rovelli: https://arxiv.org/abs/quant-ph/9609002
- Di Biagio & Rovelli: https://doi.org/10.1007/s10701-021-00429-w

## Immediate continuation

Implement UZ-01 in a separate foundations namespace using exact enumeration and tests. Add reproducible outputs to the wiki and update [[plausibility-register]] with failures and proof scope.

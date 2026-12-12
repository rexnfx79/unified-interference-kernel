---
type: query
title: Forgetting Hecke Flags and Testing the Source of Coherence
tags: [p-adic, primes, qm, information]
related: [shtuka-shapes, hecke-relative-state-selection, hecke-endpoint-measurement, local-hecke-endpoint-readout, arithmetic-crystal-hypothesis, plausibility-register]
status: open
created: 2026-12-12
updated: 2026-12-12
---

# Forgetting Hecke Flags and Testing the Source of Coherence

Lossless forgetting and refinement in the flag Hilbert space select a single coherent line inside a fixed endpoint fiber. This condition leaves coherence between different endpoint pairs free. An arithmetic operator that mixes endpoint lattices detects that coherence in the previously studied cyclic sources. Both tested source types have nonzero variance under that operator, ruling out the proposed sharp-value condition.

## Forget a lattice and refine the flag again

Use the index-\(q\) lattice chains in [[shtuka-shapes]], with initial and final lattices fixed. Give complete flags orthonormal basis vectors. For an erasure map \(\pi\) from finer records \(h\) to coarser records \(g\), let \(w(h)\) count the original flags refining \(h\). The coarse weight is \(w(g)=\sum_{\pi(h)=g}w(h)\). Define the positive normalized map

\[
F_\pi\lvert h\rangle=\sqrt{\frac{w(h)}{w(\pi(h))}}\lvert\pi(h)\rangle.
\]

The entries follow from counts and the choice of a positive, norm-normalized Hilbert-space map. Each input column has one output. The rows have disjoint support and unit norm, so \(F_\pi F_\pi^\dagger=I\). Forgetting and refining with the adjoint is the orthogonal projection \(Q_\pi=F_\pi^\dagger F_\pi\). Test the support condition \(Q_\pi\rho Q_\pi=\rho\) for every single intermediate deletion. This is a condition on states in this Hilbert-space realization.

When the two steps through a forgotten intermediate lattice return to the same tree vertex, the final lattice is \(t\) times the initial one. There are \(q+1\) intermediate choices, the lines of the two-dimensional quotient. A two-step cyclic quotient has a unique intermediate. Thus each \(Q_\pi\) enforces equal amplitudes on the flags for each such local replacement.

These replacements connect the flags with any one fixed endpoint. In the Bruhat–Tits tree each walk reduces to the unique geodesic by removing backtracks. A backtrack can be moved toward the start by changing its middle vertex to the preceding neighbor. This moves the same two-step return one edge earlier. At the root, choose a fixed neighbor for the return and repeat on the remaining walk. All walks of the given length and endpoint then have the same representative. Since the colength at each step fixes the lattice in its homothety class, these are also valid moves of the lattice flags.

Consequently the common lossless subspace is the uniform line of the endpoint fiber. For \(N\) flags, the coherent uniform state has expectation 1 on the projector onto this line. The uniform diagonal mixture of flags has expectation \(1/N\).

| Endpoint shape over \(\mathbb F_3\) | Flags | Lossless dimension | Diagonal mixture's expectation |
|---|---:|---:|---:|
| \((1,1)\) | 4 | 1 | \(1/4\) |
| \((2,2)\) | 28 | 1 | \(1/28\) |
| \((3,1)\) | 10 | 1 | \(1/10\) |
| \((4,0)\) | 1 | 1 | \(1\) |

The expectations use the projector onto the intersection of the lossless subspaces.

## Composition through a midpoint

With inherited multiplicities, the squared coefficients along two erasures multiply as \(w(h)/w(g)\cdot w(g)/w(k)=w(h)/w(k)\). The positive maps therefore compose exactly. Replacing midpoint weights by unit weights changes the result in both nontrivial depth-four fibers:

| Endpoint shape | Squared coefficient of each flag for direct forgetting | Squared coefficients through a unit-weight midpoint |
|---|---:|---|
| \((2,2)\) | \(1/28\) | \(1/208\) on 16 flags and \(1/13\) on 12 flags |
| \((3,1)\) | \(1/10\) | \(1/16\) on 8 flags and \(1/4\) on 2 flags |

For \((2,2)\), the midpoint \(tL_0\) has sixteen refinements and twelve other midpoints each have one. Counting each midpoint once gives the different coefficients in the table. Transporting the counts makes the staged and direct maps identical in both cases. The same counts also give a classical round trip. Sum the populations in a fiber, then redistribute that total in proportion to its refinement weights. This preserves the uniform diagonal distribution. The distinction between the classical and coherent sources in the losslessness test depends on using the Hilbert-space adjoint for refinement.

## The old coherent and dephased endpoint sources

An endpoint-preserving operation is block diagonal in endpoint-pair labels. Its expectation is unchanged by dephasing between those blocks. One can refine each endpoint label isometrically to its uniform flag, leaving the old relative vectors and endpoint probabilities unchanged. Both earlier sources then lie in the common lossless subspace. With those profiles fixed, each allowed endpoint pair has one flag line, and density matrix entries between the lines are free subject to positivity. Those entries supply the coherence tested in [[local-hecke-endpoint-readout]].

To test a map that mixes distinct endpoints, keep the original source and its first-line profiles from [[hecke-relative-state-selection]]. On each lab's endpoint register at depth \(d\), define \(H_{e,p}=1\) if \(e\) is an index-\(q\) child of \(p\) at depth \(d-1\), and zero otherwise. The arithmetic return is \(Q=HH^{\mathsf T}\), with entries counting common parents. For the pair use \(Q_L\otimes I\) or \(Q_L\otimes Q_R\), leaving both relative registers untouched. The measured raw moments are in the units of these unnormalized operators.

| Source | Operator | Coherent mean | Endpoint-dephased mean |
|---|---|---:|---:|
| Equal at 2 | \(Q_L\otimes I\) | \(19/7\) | \(19/7\) |
| Equal at 2 | \(Q_L\otimes Q_R\) | \(79/7\) | \(67/7\) |
| Cyclic \(2\to4\) | \(Q_L\otimes I\) | \(1845/517\) | \(1141/517\) |
| Cyclic \(3\to5\) | \(Q_L\otimes I\) | \(143511/30364\) | \(109765/30364\) |

For equal and scalar matching, the right endpoint determines the left endpoint, so tracing out the right record gives the same left state for both sources. The one-sided observable consequently cannot separate them. For both cyclic cases, different compatible left endpoints can share a parent at the same right endpoint. Their profile overlaps contribute off-diagonal terms to the coherent expectation. The two-sided observable distinguishes the coherent and dephased preparations in all six equal, scalar, and cyclic cases.

In particular, with \(W=\sum_{(e,f)\in R}\|c_e\|^2\|c_f\|^2\), the one-sided difference is the sum of arithmetic overlaps

\[
\langle Q_L\otimes I\rangle_{\mathrm{coh}}-\langle Q_L\otimes I\rangle_{\mathrm{deph}}
=\frac{1}{W}\sum_f\|c_f\|^2
\sum_{\substack{e\ne e'\\(e,f),(e',f)\in R}}
Q_L(e,e')\langle c_e,c_{e'}\rangle .
\]

This predicts which endpoint terms the return operator can see. It vanishes whenever there is at most one left endpoint for each right endpoint.

The first and second moments were tested in all twelve operator and relation combinations. Both sources have strictly positive variance in every case. A condition that demands a sharp eigenvalue of either arithmetic return therefore rejects the supplied coherent source as well. The finite result isolates a counting-based off-diagonal observable and a limit of the proposed descent condition. The arithmetic inputs are the lattices and their incidences. The Hilbert space, the positive normalized erasure, and the lossless-state condition are declared parts of the realization. See [[plausibility-register]].

## Reproduction

    python3 -m foundations.arithmetic_crystal.experiments.ac02_hecke_descent
    python3 -m unittest foundations.arithmetic_crystal.test_hecke_descent

The tests check local fiber sizes over three residue fields, composition through several cuts, the classical control, and the return moments. The depth-two equal-match moments are cross-checked by applying the parent and child incidence maps directly to basis coefficients. All comparisons use exact rational arithmetic.

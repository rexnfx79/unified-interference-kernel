---
type: query
title: Hecke Correspondences Select Relative States in the Finite Adelic Model
tags: [p-adic, primes, qm, information]
related: [adelic-phase-consistency, arithmetic-crystal-hypothesis, finite-hecke-composition-test, shtuka-shapes, plausibility-register]
status: open
created: 2026-12-10
updated: 2026-12-10
---

# Hecke Correspondences Select Relative States in the Finite Adelic Model

With the collective phase constraints and CHSH settings held fixed, arithmetic endpoint matching changes the relative state. The shape-only control always prepares a product state. A held-out two-step test distinguishes cyclic quotients from scalar dilation. Scalar dilation has an exact degeneracy with equal endpoint matching at the intermediate depth.

## Fixed realization and controls

Let \(c_e^{(d)}(u)\) count the index-three lattice chains of length \(d\) that end at \(e\) and start with line \(u\). Use the same order of four first lines at each depth. Identify those lines with \(000,110,101,011\) in the zero-sum binary relative space of [[adelic-phase-consistency]]. For a specified endpoint relation \(R\), form the pure relative state with amplitudes

\[
K_{uv}(R)=\sum_{(e,f)\in R}c_e^{(d)}(u)c_f^{(d')}(v).
\]

Normalize the whole vector once. In the three-copy adelic sector this vector is tensored with the fixed Bell state of the collective bits. The tensor embedding preserves both diagonal constraints for every \(K\). A direct check with six binary registers evaluates the same \(X_1X_2\) and \(Z_1Z_3\) relative observables. These act as the low-bit flip \(u\mapsto u\mathbin{\mathrm{xor}}1\) and the sign \((-1)^u\) on the four labels. Alice uses \(X,Z\), and Bob uses \((X+Z)/\sqrt2,(X-Z)/\sqrt2\).

The shape-only control allows every left incidence to match every right incidence within the given pair of Smith shapes. The profile sum of either side in each block is constant across the first lines because the lattice group acts transitively on those lines and preserves the block. The control matrix is therefore proportional to the all-ones matrix, yielding a product relative state and fixed CHSH \(\sqrt2\). The one-sided permutation control keeps both profile multisets, the endpoint degrees within each block, and the shape pairs. It changes the pairing by permuting right incidences within a block. For a composed relation, such a shuffle can yield repeated edges and is a counting control.

## Equal-depth results

Matrices for exact arithmetic relations have common diagonal \(a\) and common off-diagonal \(b\) by simultaneous symmetry of the four first lines. The fixed witness is

\[
\langle XX\rangle=1,\qquad
\langle ZZ\rangle=\frac{a^2-b^2}{a^2+3b^2},\qquad
S=\sqrt2\bigl(1+\langle ZZ\rangle\bigr).
\]

Exact endpoint matching exceeds \(2\) at depths 1–7 and gives \(1.976814\) at depth 8. For depths 2 and 3, some of the 512 shuffled controls also exceed \(2\), with counts 20 and 2 respectively. The other sampled equal-depth cases give zero shuffle violations. At depth 1, the exhaustive control gives two ties out of 24. At depth 2, the exact matched score is \(34\sqrt2/19\). Enumerating all contingency tables with row and column totals three accounts for every labeled permutation of the twelve primitive endpoints. The conditional shuffle probability of any CHSH violation is \(5743/184800\). The probability of reaching the matched score is \(1/184800\). The arithmetic comparison uses the size of the fixed score and its null distribution.

## Held-out two-step composition

The equal-depth calculation discards the total scaling of the endpoint only after the colength fixes a lattice in each reachable homothety class. On the associated four-regular Bruhat–Tits tree, write \(A\) for adjacency. Let \(U\) denote the four neighbors of the starting vertex, and use \((A^n)_{U,U}\) for the matrix restricted to their rows and columns. A path from first line \(u\) to a specified endpoint at depth \(d\) has multiplicity given by \(A^{d-1}\). Hence equal endpoint matching gives \((A^{2d-2})_{U,U}\).

Fix two depth gaps \(2\to4\) and \(3\to5\). For scalar dilation \(f=te\), the tree endpoints agree, giving \((A^{2d})_{U,U}\). This is exactly the equal-endpoint matrix for depth \(d+1\). For the cyclic quotient \(e/f\), the tree endpoints are distance two apart. Its adjacency is \(A^2-4I\), because there are four two-step returns to each vertex and one two-step path to each vertex at distance two. Thus the predicted matrix is \((A^{2d+2}-4A^{2d})_{U,U}\). The radial walk recurrence gives these values independently of lattice normal form. Direct lattice enumeration matches every entry.

| Depths | Relation | Predicted and observed \(a,b\) | Fixed CHSH | Largest of 512 shuffled scores |
|---|---|---:|---:|---:|
| \(2\to4\) | Scalar dilation | \(28,10\) | 2.306577 | 2.068217 |
| \(2\to4\) | Cyclic quotient | \(120,57\) | 2.067292 | 1.630558 |
| \(3\to5\) | Scalar dilation | \(232,97\) | 2.179741 | 1.867247 |
| \(3\to5\) | Cyclic quotient | \(1164,570\) | 2.039487 | 1.593957 |

The direction is from a lattice relation to a relative state and its fixed quantum readout. The scale is a rank-two local lattice system with four relative labels and two laboratories. The numerical separation from randomized controls shows sensitivity to the specified pairing in this model. Scalar dilation demonstrates a limit on distinguishing correspondences from this readout. The recipe supplies coherent path summation, normalized states, and the Born rule. The adelic compatibility constraints admit other states, as shown in [[adelic-phase-consistency]]. An independently motivated rule for when physical states and operations use these correspondences remains open.

## Reproduction

[[hecke-endpoint-measurement]] keeps the other outcomes of a complete measurement on the endpoint register and identifies which distinctions survive the announced corrections.

    python3 -m foundations.arithmetic_crystal.experiments.ac02_hecke_relative
    python3 -m unittest foundations.arithmetic_crystal.test_hecke_relative

The tests compare the embedded operator expectations, the earlier equal-endpoint preparation, the shape and shuffle controls, and the exact two-step predictions. The 512 shuffled scores per sampled case use seed 20261210. Reported decimals are for readability. Comparisons against the classical and quantum bounds use rational squared scores.

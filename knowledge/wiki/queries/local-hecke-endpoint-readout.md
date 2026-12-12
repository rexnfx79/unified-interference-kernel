---
type: query
title: Local Fourier Readout of Hecke Endpoints
tags: [p-adic, primes, qm, information]
related: [hecke-endpoint-measurement, hecke-relative-state-selection, arithmetic-crystal-hypothesis, adelic-phase-consistency, plausibility-register]
status: open
created: 2026-12-12
updated: 2026-12-12
---

# Local Fourier Readout of Hecke Endpoints

The cyclic \(3\to5\) source supports an all-outcome CHSH violation with separate endpoint measurements, pre-setting announcements, and one angle calibrated on equal matching at depth 2. The best Pauli corrections at the original \(45^\circ\) angle give only \(1.956630\). The calibrated angle gives \(2.140463\) with the same corrections. These tests use the coherent branch-labelled source of [[hecke-endpoint-measurement]] and keep its collective Bell factor fixed and inaccessible.

## Local protocol

At each lab, divide its endpoint lattice by its common scalar power of \(t\). The resulting quotient type fixes the projective line over the corresponding truncated ring. Use the constant Klein four matrices from the first-line labeling to send the leading line to the reference direction. The normalized projective line in that direction labels the local orbit. Measure the orbit and then the Fourier character of the direction within that orbit. A central lattice is a one-point orbit.

For an announced orbit pair, let \(E\) be its allowed set of leading-direction pairs. If the local Fourier characters are \(a,b\), the unscaled relative matrix is

\[
B_{ab}=\sum_{(u,v)\in E}\chi_a(u)\chi_b(v)c_u c_v^{\mathsf T}.
\]

The outcome weight is \(\|B_{ab}\|_F^2\) divided by the product of the two orbit sizes, with an additional common normalization for the whole source. Summing over the local Fourier outcomes gives the full probability of the orbit pair. The computation keeps all outcomes and the labs announce their records before the CHSH settings are chosen.

Common translation symmetry makes the conditional \(XX\) moment equal \(\chi_{a+b}(1)\), with addition of character labels in the Klein four group. Alice's character correction makes \(XX=1\). For \(ZZ\), compare leaving the sign unchanged, choosing its sign from the average over the allowed edges of the announced orbit pair, and choosing the best sign given both announced characters. The geometry rule uses only the orbit pair and the known correspondence. The last rule attains the triangle-inequality bound given this local Fourier measurement and Pauli sign corrections. The actual direction difference is never measured.

## Results and settings

In the original comparison Bob's axes remain \((X\pm Z)/\sqrt2\). The second comparison fixes the slope \(t=3/7\) in \((X\pm tZ)/\sqrt{1+t^2}\), from the depth-2 equal-match value of \(ZZ\) already obtained in [[hecke-endpoint-measurement]]. The slope stays fixed across the sweep. The last column gives the diagnostic maximum with the best single slope for each source, also fixed across its outcomes.

| Relation | Phase only at \(45^\circ\) | Geometry sign at \(45^\circ\) | Best signs at \(45^\circ\) | Best signs at \(t=3/7\) | Best signs and slope |
|---|---:|---:|---:|---:|---:|
| Equal at 2 | 2.020305 | 2.020305 | 2.020305 | 2.175935 | 2.175935 |
| Equal at 3 | 2.308608 | 2.308608 | 2.308608 | 2.336545 | 2.366407 |
| Scalar \(2\to4\) | 1.992755 | 1.992755 | 1.992755 | 2.160588 | 2.160884 |
| Cyclic \(2\to4\) | 1.701433 | 1.701433 | 1.701433 | 1.998296 | 2.040831 |
| Scalar \(3\to5\) | 2.146913 | 2.146913 | 2.146913 | 2.246467 | 2.252487 |
| Cyclic \(3\to5\) | 1.586915 | 1.905490 | 1.956630 | 2.140463 | 2.142062 |

The complete sweep covers equal depths 1–8 and all four two-step cases. The common calibrated slope gives violations in eleven of the twelve cases with the best signs. For cyclic \(3\to5\), it gives \(1.934500\) with phase correction alone and \(2.111973\) with the geometry sign. The older joint measurement with access to the actual difference gave \(2.224066\) at \(45^\circ\). That protocol has a different measurement record.

If the corrected mean is \(XX=1, ZZ=z\), then the rotated score is \(2(1+tz)/\sqrt{1+t^2}\). It is maximized at \(t=z\). The corrected state has \(YY=-z\) and vanishing mixed-axis correlators, by its \(XX=+1\) support and real amplitudes. This also gives the ceiling \(2\sqrt{1+z^2}\) over traceless projective settings on the chosen logical qubits for that corrected ensemble.

For \(0<z<1\), the violating slopes are \(0<t<2z/(1-z^2)\). In cyclic \(2\to4\), \(z=105/517\), so the upper limit is \(54285/128132\), just below the common \(3/7\) calibration. This explains the near miss without changing the calibrated test.

## Supply of coherence and geometric information

For a cyclic relation, differing noncentral leading directions are possible only when both tree radii are one. The distance through the root is the sum of the two radii and has to equal two. In the \(3\to5\) case the resulting \((2,1),(3,2)\) orbit pair has the twelve distinct-direction edges \(u\ne v\). Its source before readout has Schmidt probabilities \(3/4,1/12,1/12,1/12\), from the singular values of the incidence matrix with ones off the diagonal. The individual path-profile norms are constant on each orbit. The coherent source therefore supplies entanglement before the local measurements.

The independent endpoint control with the original shape-pair probabilities gives \(XX=1, ZZ=0\) after the same type of local readout and corrections. Its score is \(\sqrt2\) at \(45^\circ\), and the calibrated slope also gives a score below 2. With the collective factor isolated, the control is a mixture of products across the two labs. The local measurements and classical announcements preserve its separability.

Dephasing the original endpoint register preserves the probabilities of each allowed edge and removes interference between them. Keeping all the coherent run's Pauli decisions fixed, mix the original density matrix with this dephased density matrix in proportions \(\eta\) and \(1-\eta\). For cyclic \(3\to5\), the best-sign score at \(t=3/7\) crosses 2 at \(\eta\approx0.9265035\). This is a threshold for this dephasing model and readout. The two controls separate the role of the allowed endpoint graph from the role of the supplied coherent amplitudes.

The direction of the comparison is from finite Hecke relations to a supplied quantum source and then to relative-spin measurements. The local protocol uses a narrower class of operations than the joint direction measurement. Its reported optimum is confined to the tested Fourier readout and Pauli corrections. The relation and the physical preparation of its coherent endpoint state remain separate inputs. See [[plausibility-register]].

## Reproduction

[[hecke-forgetting-and-coherence]] tests whether arithmetic composition can independently select the coherence supplied here.

    python3 -m foundations.arithmetic_crystal.experiments.ac02_local_endpoint_measurement
    python3 -m unittest foundations.arithmetic_crystal.test_local_endpoint_measurement

The tests check the group action and orbit sizes, edge counts and completeness, agreement with the earlier phase-only scores, both controls, and the fixed-angle and dephasing thresholds. Comparisons with the CHSH bound use exact rational squared scores.

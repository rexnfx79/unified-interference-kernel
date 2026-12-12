---
type: query
title: Complete Fourier Measurement of Hecke Endpoint Records
tags: [p-adic, primes, qm, information]
related: [arithmetic-crystal-hypothesis, adelic-phase-consistency, hecke-relative-state-selection, finite-hecke-composition-test, plausibility-register]
status: open
created: 2026-12-10
updated: 2026-12-12
---

# Complete Fourier Measurement of Hecke Endpoint Records

The uniform endpoint projection in [[hecke-relative-state-selection]] selects a single outcome. A complete Fourier measurement with local corrections supports a CHSH violation using every outcome in some of the same preparations. It distinguishes scalar dilation from equal matching at the intermediate depth, even when the two selected pure states coincide. Full alignment has its own degeneracy. With the same probabilities for the pairs of Smith shapes, independent endpoint choices give the identical corrected relative ensemble.

## Fixed preparation and measurement

For an endpoint relation \(R\) and the existing first-line profiles \(c_e,c_f\), retain the endpoint registers from the prepared state

\[
\lvert\Omega_R\rangle=\frac{1}{\sqrt W}\sum_{(e,f)\in R}\lvert e,f\rangle\lvert c_e\rangle_A\lvert c_f\rangle_B,
\qquad W=\sum_{(e,f)\in R}\|c_e\|^2\|c_f\|^2 .
\]

The collective Bell factor is fixed and unused in these measurements. A branch is grouped by its two Smith shapes. On each noncentral side, divide its lattice by the common power of \(t\), then reduce modulo \(t\) to obtain the leading line. When both directions are present, also record their difference \(\delta\) under the established Klein four labeling. When only one direction is present, use that direction and take \(\delta=0\).

At fixed shapes and \(\delta\), the simultaneous translations of the first lines leave the branch counts unchanged. The profiles within one direction class coincide, so its uniform vector is the only populated endpoint mode there. For four directions \(g\) with \(m\) branches per direction, apply the four-character Fourier measurement. If \(P_g=c_e c_f^{\mathsf T}\) at direction \(g\), the unnormalized conditional matrix for character \(\chi\) is \(B_\chi=\sum_g\chi(g)P_g\). Its probability is \(m\|B_\chi\|_F^2/(4W)\). When both sides are central, use the one populated mode. The squared norms of all outcomes sum to the branch mass by character orthogonality.

Announce the record before measurement settings are selected. Compare ignoring the outcomes, applying the character phase on Alice, and also translating Bob by \(\delta\). Use the same relative CHSH axes in every case. All three scores average the signed correlators over every trial. The uniform acceptance column below is a separate calculation for the earlier single global projection.

## Results

| Relation | Uniform acceptance | Ignore record | Phase only | Phase and translation |
|---|---:|---:|---:|---:|
| Equal at 1 | 0.250000 | 1.414214 | 2.828427 | 2.828427 |
| Equal at 2 | 0.208791 | 1.414214 | 2.020305 | 2.020305 |
| Equal at 3 | 0.073243 | 1.276614 | 2.308608 | 2.308608 |
| Equal at 4 | 0.038218 | 1.379781 | 1.967290 | 1.967290 |
| Equal at 5 | 0.015416 | 1.266722 | 2.033211 | 2.033211 |
| Equal at 6 | 0.006779 | 1.350164 | 1.901882 | 1.901882 |
| Equal at 7 | 0.002689 | 1.276579 | 1.917942 | 1.917942 |
| Equal at 8 | 0.001103 | 1.334727 | 1.853896 | 1.853896 |
| Scalar \(2\to4\) | 0.236888 | 1.366002 | 1.992755 | 1.992755 |
| Cyclic \(2\to4\) | 0.099799 | 0.462286 | 1.701433 | 1.701433 |
| Scalar \(3\to5\) | 0.095306 | 1.232074 | 2.146913 | 2.146913 |
| Cyclic \(3\to5\) | 0.053279 | 0.557414 | 1.586915 | 2.224066 |

Equal matching at depth 3 and scalar dilation \(2\to4\) both gave the same \(2.306577\) on the uniform outcome. The complete protocol separates them, with respective corrected scores \(302\sqrt2/185\) and \(31\sqrt2/22\). In cyclic \(3\to5\), the direction-dependent translation moves the average from below to above the local bound.

In the primitive part of equal matching at depth 2, every character gives the same maximally entangled relative state after the phase correction. All four outcomes can therefore be used, with their total probability \(3/7\) in the supplied source. At the nonprimitive shape \((2,1)\) at depth 3, the trivial and nontrivial characters have different Schmidt spectra. Their corrected matrices have singular values \((49,9,9,9)\) and \((21,21,9,9)\), respectively, before normalization. Local unitaries cannot turn every outcome into the trivial-character state there.

## Where the geometric distinction survives

After Alice's phase correction, every populated outcome has \(XX=1\). The character measurement and phase correction preserve the average \(ZZ\). Translating Bob by \(\delta\) makes the two profile biases have the same sign. If \(a_e,b_e\) are the largest and smallest entries of \(c_e\), this gives the closed prediction

\[
\frac{S_{\mathrm{aligned}}}{\sqrt2}
=1+\frac{\sum_{(e,f)\in R}(a_e^2-b_e^2)(a_f^2-b_f^2)}{W}.
\]

The endpoint sum vanishes for an individual pair if either side is central. The prediction agrees with the direct Fourier calculation on all twelve cases.

After both corrections the conditional matrix at fixed shape pair and character is independent of \(\delta\). The probability of that character within the block is independent of \(\delta\) as well. Holding the weight of each shape pair fixed and choosing the endpoints independently therefore reproduces the full corrected ensemble, including its CHSH score. With the phase correction alone, the independent control has \(S=\sqrt2\). The signed direction correlation can survive if the translation is omitted, as for equal matching at depth 3.

The independent control has product endpoint and relative registers conditional on a shape pair. Local processing of those registers with announcements before settings preserves separability. The joint difference measurement in the tested protocol supplies a distinct operation. For equal matching, the known equality of the endpoint labels permits a local completion on the original correlated source. Both labs can use the same orbit indexing within each shape and measure their direction registers separately in the Fourier basis. Local character outcomes \(a,b\) combine as \(a\mathbin{\mathrm{xor}}b\). Summing the four pairs with a given combined outcome recovers the probability and conditional matrix of the joint calculation.

The demonstrated map is from finite Hecke path profiles and an explicit quantum instrument to observable correlations. The outcome records reveal distinctions that the single projection discards. The shape-matched independent control limits what a fully corrected signal can establish about the endpoint relation. A physical extension must specify how the endpoint registers and their available operations arise. See [[plausibility-register]].

## Reproduction

[[local-hecke-endpoint-readout]] replaces the joint endpoint measurement with two local Fourier measurements and tests a common calibrated angle and the role of source coherence.

    python3 -m foundations.arithmetic_crystal.experiments.ac02_endpoint_measurement
    python3 -m unittest foundations.arithmetic_crystal.test_endpoint_measurement

The checks use exact rational probabilities and scores divided by \(\sqrt2\). They cover leading directions, the complete measurement, the shape-matched independent ensemble, the primitive and nonprimitive phase comparison, and the local Fourier decomposition for equal matching.

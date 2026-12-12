---
type: synthesis
title: Arithmetic Crystal Hypothesis
tags: [meta, p-adic, primes, spectral, qm, information]
related: [fountainhead-hypothesis, foundations-obstruction-map, adelic-phase-consistency, shtuka-shapes, finite-hecke-composition-test, absolute-shtukas, plausibility-register]
status: philosophical
created: 2026-12-10
updated: 2026-12-12
---

# Arithmetic Crystal Hypothesis

> Reality may possess an underlying, timeless mathematical order whose different realizations produce arithmetic, geometric and quantum structures. Physical space, time and matter may be properties of those realizations rather than components of the original structure.

The testable question in this branch of [[fountainhead-hypothesis]] is which observables and states arise from a specified arithmetic compatibility rule. A proposed map must state the arithmetic object, the target, what composition it preserves, and which input selects the observations or probabilities. The ontology stays philosophical pending a prediction that distinguishes physical theories.

## Three comparison models

| Model | Precisely what is shared | Scope of the comparison |
|---|---|---|
| \(p\)-adic model sets | An internal \(p\)-adic selection window fixes point-set autocorrelations and diffraction through a cut-and-project scheme. | Arithmetic order and a spectral readout. [Baake, Moody and Schlottmann](https://arxiv.org/abs/math-ph/9901008) |
| \(p\)-adic holography | A scalar model on a Bruhat–Tits tree has boundary correlators over a \(p\)-adic field. | A specified mathematical model. Inverse reconstruction from restricted boundary data is a separate question. [Gubser et al.](https://arxiv.org/abs/1605.01061) |
| Prismatic \(F\)-crystals | Prismatic \(F\)-crystals on \(\mathcal O_K\) are equivalent to lattices in crystalline Galois representations for complete discretely valued mixed-characteristic \(K\) with perfect residue field. | A precise arithmetic comparison with a different meaning of crystal than the spatial model-set construction. [Bhatt and Scholze](https://arxiv.org/abs/2106.14735) |

## AC-02. Local phase and global consistency

[[adelic-phase-consistency]] gives the exact finite realization, the missing-place controls, and the obstruction to extending the normalizable invariant state to the full adelic Hilbert space. The one-copy global diagonal algebra is abelian. With three binary copies under a single collective constraint, local relative Weyl operators can both preserve the sector and anticommute. Two coherent states satisfying the very same collective constraints give different CHSH scores under the same measurements. This is a testable distinction between identifying an algebra of observables and selecting a physical state.

[[hecke-relative-state-selection]] uses first-line profiles from [[finite-hecke-composition-test]] to supply a concrete relative state. The endpoint pairing gives a different fixed score from shape-only matching. The same construction predicts different states for scalar and cyclic two-step correspondences, with scalar dilation equivalent to matching at the intermediate depth. This checks the map within the supplied quantum model. A physical prediction still requires an independent rule selecting the correspondence and its coherent realization. Contextuality tests need a specified measurement scenario. Gross's odd-dimensional pure-state Hudson theorem and the odd-dimensional stabilizer subtheory give controls for testing a route from arithmetic phases to contextuality. [Gross](https://arxiv.org/abs/quant-ph/0602001) · [Schmid et al.](https://doi.org/10.1103/PhysRevLett.129.120403)

[[hecke-endpoint-measurement]] distinguishes scalar dilation from equal matching when all outcome records are considered. With both corrections applied and the record discarded, independent endpoint choices at the same shape frequencies reproduce the corrected relative ensemble. This shows how the supplied measurement affects which arithmetic distinctions remain available.

[[local-hecke-endpoint-readout]] shows that the supplied coherent cyclic source can violate CHSH with separate endpoint readouts and a common calibrated angle. Dephasing the source destroys the violation while keeping the same endpoint populations.

[[hecke-forgetting-and-coherence]] tests lossless Hecke flag forgetting as an arithmetic condition. Inherited counts give a composable normalized map and determine the uniform coherent line per fixed endpoint in its Hilbert-space realization. Distinct endpoint pairs remain separate blocks. A return operator coupling those blocks detects coherence while failing to select the previously supplied source by a sharp-value condition.

## AC-01. Exact calibration with valuation-parity order

Let \(f_p(n)=1\) if \(n\ne0\) has even \(v_p(n)\), and \(0\) otherwise. The clopen shells \(p^{2j}\mathbb Z_p\setminus p^{2j+1}\mathbb Z_p\) form its internal window, with boundary contained in \(\{0\}\). The case \(p=2\) is the period-doubling point set up to translation and the convention at one point. [Baake and Grimm, §4.3](https://arxiv.org/abs/1205.3633)

For a nonzero candidate period \(h\), take \(n=p^{v_p(h)+1}\). Then \(n+h\) has valuation \(v_p(h)\), opposite in parity to \(n\). Approximating \(f_p\) by residues modulo \(p^D\) changes a set of density at most \(p^{-D}\). For words of length \(L\), choose \(p^D\ge L\) minimal. Each starting residue gives at most two possible words, since at most one position is unresolved. Word complexity is at most \(2pL\) and the topological entropy of the shift hull is zero.

The mean density \(D_p\), pair autocorrelation \(\eta_p\), and Fourier–Bohr amplitudes \(A_p\) are

\[
D_p=\frac{p}{p+1},\qquad
\eta_p(0)=D_p,\qquad
\eta_p(h)=D_p-\frac{p^{-v_p(h)}}{p+1}\quad(h\ne0),
\]
\[
A_p(k)=D_p(-1/p)^s
\quad\text{if the reduced denominator of \(k\) is \(p^s\)}.
\]

All other frequencies have amplitude zero. The autocorrelation formula follows by considering the two disjoint events in which one of \(n,n+h\) has valuation strictly higher than \(v_p(h)\), then summing the surviving even shells. For the amplitude, expand \(f_p\) in the Haar mean-square limit as \(\sum_{j\ge0}(-1)^j 1_{p^j\mathbb Z_p}\). At a character of exact denominator \(p^s\), only the terms \(j\ge s\) survive and they give the displayed geometric series. The Fourier basis of \(\mathbb Z_p\) gives pure point diffraction with Bragg intensities \(\lvert A_p(k)\rvert^2\). The character sums and pair correlations were checked against periodic cells over \(p=2,3,5,7\).

The ideal frequency support identifies \(p\) within the valuation-parity family at a known lattice scale. Translating the point set changes Fourier phases and leaves intensities identical. Periodic approximants can agree closely at finite resolution, so noisy reconstruction needs a declared observation budget and periodic and stochastic controls before a recovery claim.

## Evidence and scope

AC-01 and AC-02 have explicit maps within their mathematical models. A physical derivation requires independently specified states, operations, observables, and a test that could rule it out. AC-03 is a bounded inverse problem if the bulk is withheld. AC-04 is the quantum benchmark suite after a candidate specifies its observables and composition. AC-05 requires an intertwining map between separately defined dynamics. [[absolute-shtukas]] remains a watch item alongside these experiments. See [[plausibility-register]] for the bounded claims and negative results.

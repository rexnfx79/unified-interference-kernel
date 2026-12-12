---
type: query
title: Adelic Phase Consistency and Admissible Observables
tags: [p-adic, primes, qm, information]
related: [arithmetic-crystal-hypothesis, shtuka-bell-descent-test, finite-hecke-composition-test, universe-zero-constraint-search, plausibility-register]
status: open
created: 2026-12-10
updated: 2026-12-10
---

# Adelic Phase Consistency and Admissible Observables

AC-02 tests what exact additive phase balance buys in a finite Weyl model. It gives a commuting diagonal constraint algebra, and in a collective sector it allows noncommuting local observables. The constraints alone leave the Bell score of those collective observables undetermined.

## Exact rational slice

Use \(\chi_\infty(r)=e^{-2\pi ir}\) and \(\chi_p(r)=e^{2\pi i\{r\}_p}\), with \(\{r\}_p\in\mathbb Z[1/p]\cap[0,1)\) chosen so \(r-\{r\}_p\) is \(p\)-integral. Subtracting all finite-place fractions from \(r\) leaves a rational integral at every prime, hence an integer. This proves the product identity with this sign convention. For \(r=1/6\), the phases in real, \(2\)-adic, and \(3\)-adic order are \(-60^\circ,180^\circ,240^\circ\). [Fourier Analysis on Number Fields, chapter 7](https://webusers.imj-prg.fr/~julien.marche/Ref_GL_GT/Fourier_Analysis_on_Number_Fields.pdf#page=290)

Fix \(a=k/N\) and \(b\) integral. For \(p^e\mid N\) with \(e=v_p(N)\), put \(m_p=N/p^e\). The finite-place position label is in \(\mathbb Z/p^e\), and the shift by \(a\) changes it by \(k m_p^{-1}\bmod p^e\). Modulation acts on label \(z\) by the common root of unity \(\zeta_N=e^{2\pi i/N}\) raised to \(b m_p z\). The real-place position label is in \(\mathbb Z/N\), its shift is \(k\), and modulation acts by \(\zeta_N^{-bz}\). These are finite counting Hilbert spaces modeling this rational slice.

The local commutator exponents are \(-kb\) at the real place and \(kb\,c_p\) at \(p\), with \(c_p=m_pm_p^{-1}\bmod N\) where the inverse is modulo \(p^e\). The \(c_p\) are the CRT idempotents. Their sum is \(1\bmod N\). Holding the real sign fixed forces these coefficients within the family of local additive pairings tested. If a set of finite places is removed, the commutator at \(k=b=1\) has order the product of the removed prime powers. Nontrivial scalar commutation forbids a common eigenvector, since the two operator orders would give the same nonzero eigenvalue product on that vector.

## A finite invariant state and its measurement limits

Combine the finite labels into \(y=\sum_p m_p z_p\bmod N\) and call the real label \(x\). The diagonal translation shifts both labels by \(k\). Diagonal modulation multiplies \(\lvert x,y\rangle\) by \(\zeta_N^{b(y-x)}\). Joint eigenvectors are the discrete Fourier states along each orbit of fixed difference \(d=y-x\):

\[
\lvert\Psi_{j,d}\rangle=N^{-1/2}\sum_x\zeta_N^{-jx}\lvert x,x+d\rangle.
\]

Imposing \(+1\) for both generators selects \(\lvert\Psi_{0,0}\rangle\). The joint spectrum is simple, so the globally diagonal generators and their commutant have a common classical joint description. With constraints on preparation and separately allowed measurements, \(N=6\) gives a logical qubit on each side. Shift by \(3\) and modulation by the label parity are anticommuting involutions. On the invariant state the corresponding pair expectations are \(XX=ZZ=1\) and \(XZ=ZX=0\), giving CHSH \(2\sqrt2\) with Bob's rotated axes. Dephasing in the counting basis changes \(XX\) to zero and gives \(\sqrt2\). The local Pauli measurements in this single-copy example need not preserve the common invariant line.

The full adelic Schrödinger representation has a stronger obstruction. Any \(L^2(\mathbb A_\mathbb Q)\) vector invariant under the rational translation by \(1\) has identical squared norm on every real unit strip, with the finite adelic coordinates translated along with it. A finite total norm forces each strip norm to vanish. This rules out a nonzero normalizable common invariant vector there. The finite invariant vector belongs to the finite model.

## Collective constraints and a counterexample to state selection

With \(m\) copies at a prime \(p\), impose a single simultaneous shift and a single product of phase operators across all copies at both laboratories. Relative translation and modulation masks \(u,v\in\mathbb F_p^m\) preserve these constraints when \(\sum_i u_i=\sum_i v_i=0\). Their local commutator depends on \(u\cdot v\) over \(\mathbb F_p\). The zero-sum space has orthogonal complement spanned by the all-ones vector, so its restricted pairing has rank \(m-1\) if \(p\nmid m\) and \(m-2\) otherwise. In particular, at \(p=2\) one or two copies give no paired native relative masks with a nontrivial commutator. Three copies do. At odd \(p\), two copies already suffice for noncommutation in this mask family.

For three binary copies, choose \(u=(1,1,0)\) and \(v=(1,0,1)\) on both sides. This gives \(X_1X_2\) and \(Z_1Z_3\). They preserve the collective sector and anticommute locally. The sector has dimension \(16\): exactly half of the \(64\) computational basis labels satisfy phase balance, and the simultaneous shift makes a two-element orbit on those labels. The product of three matched Bell pairs gives \(XX=ZZ=1\) for the relative measurements and yields \(2\sqrt2\). The normalized coherent sum over just \(\lvert000,000\rangle,\lvert111,111\rangle\) also satisfies both collective constraints. It gives \(XX=0\) and \(ZZ=1\) for the same observables, hence a score of \(\sqrt2\) under the same settings. Imposing balance separately on each copy would instead select one line and remove these local relative operations.

For each laboratory define \(s=\sum_i x_i\bmod2\) and \(r=x+s(1,1,1)\). This is a bijection to a collective bit and a zero-sum relative label. The common constraints fix a Bell state on the two collective bits and leave the two relative labels free. Every zero-sum translation or modulation acts only on \(r\). In these coordinates the two-term coherent control has relative label \(r=0\) at each laboratory, giving a product state for the entire relative measurement algebra.

The state comparison locates the gap in the proposed bridge. Phase balance constrains a representation. The chosen tensor spaces, Born probabilities, measurements, and the additional state selection enter the Bell calculation. A candidate arithmetic realization must predict the latter with an independent rule and state how observers can access the resulting operators. The arithmetic-to-physics direction remains open within the bounds recorded in [[plausibility-register]].

## Reproduction

[[hecke-relative-state-selection]] implements a concrete candidate for the missing state-selection rule and tests it against one-sided endpoint shuffles and two-step lattice composition.

Run `python3 -m foundations.arithmetic_crystal.experiments.ac02_adelic_phases` and `python3 -m unittest foundations.arithmetic_crystal.test_experiments` from the repository root. The tests use rational turns and modular phase exponents, check deletion of single and multiple places, apply the local operators directly to basis labels, check the joint Fourier states, and verify the collective counterexample. They do not depend on a numerical tolerance for the phase or Bell identities.

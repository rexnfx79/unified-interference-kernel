---
type: query
title: A Descent Test for Shtukas and Bell Contexts
tags: [p-adic, qm, information, meta]
related: [shtuka-shapes, foundations-obstruction-map, universe-zero-constraint-search, plausibility-register, quantum-information]
status: open
created: 2026-12-10
updated: 2026-12-10
---

# A Descent Test for Shtukas and Bell Contexts

**Results.** A rank-one function-field shtuka and the perfect-parity rule of a PR box give the same order-two monodromy on a two-element fiber. That comparison predicts how the obstruction to a global choice changes under pullback. A separate \(\mathrm{GL}_2\) Hecke modification supplies a four-point space whose translation and character operators realize the Peres–Mermin square.

## Arithmetic control

Take \(X=\mathbb P^1_{\mathbb F_3}\) and two zero-leg \(\mathbb G_m\)-shtukas \(\mathcal S_+\) and \(\mathcal S_-\) on the trivial line bundle. Their Frobenius isomorphisms \(\sigma^*\mathcal O\to\mathcal O\) are multiplication by \(+1\) and \(-1\), respectively. Over \(\mathbb F_{3^d}\), \(\sigma\) acts on base scalars by cubing and fixes \(X\). An isomorphism is multiplication by a nonzero scalar \(u\) satisfying \(u=-u^3\), or \(u^2=-1\).

The isomorphism scheme is \(\operatorname{Spec}(\mathbb F_3[u]/(u^2+1))\simeq\operatorname{Spec}\mathbb F_9\). Over the algebraic closure its two points \(i,-i\) are exchanged by Frobenius, since \(i^3=-i\). This gives the nonzero torsor class in \(H^1_{\text{ét}}(\operatorname{Spec}\mathbb F_3,\mathbb Z/2)\). The twist becomes trivial over \(\mathbb F_{3^d}\) exactly when \(d\) is even. In the untwisted control \(\operatorname{Isom}(\mathcal S_+,\mathcal S_+)\), the equation is \(u^2=1\), with two rational solutions. Both shtukas have empty leg data, so the comparison uses the descent of their isomorphisms. [Global shtuka convention, Lafforgue §7](https://arxiv.org/abs/1803.03791) · [Galois description of finite étale schemes, Stacks Project §58.2](https://stacks.math.columbia.edu/tag/04JI)

## Bell control and comparison

Take the four CHSH contexts \((x,y)\) with \(x,y\in\{0,1\}\). Form a square \(\Gamma=K_{2,2}\) with vertices for the two settings of each party and an edge for each jointly measured pair. On edge \((x,y)\), the PR rule requires outcome bits \(a_x+b_y=xy\bmod 2\). More generally an edge label \(c_{xy}\) transports a bit \(s\) from one endpoint to the other by \(s\mapsto s+c_{xy}\).

A relabeling of the two outcomes at any vertex adds a coboundary to \(c\). A global assignment exists exactly when the sum of the four edge labels vanishes in \(\mathbb F_2\). For \(c_{xy}=xy\), one trip around the square flips the bit. In cohomology this is the nonzero element of \(H^1(\Gamma,\mathbb Z/2)\). Giving the two allowed pairs equal weight on each edge makes both marginals uniform and gives the PR correlations \(S=4\). [Popescu–Rohrlich](https://doi.org/10.1007/BF02058098) · [Abramsky–Brandenburger, §§2–3](https://arxiv.org/abs/1102.0264)

Identify the fiber labels \(0,1\) with \(i,-i\) and one traversal of the square with the Frobenius generator. Both actions factor through the same two-element group acting by a swap. On the graph, pulling back along a connected cover that winds \(d\) times replaces the swap by its \(d\)-th power. On the arithmetic side, a degree-\(d\) field extension replaces Frobenius by its \(d\)-th power. Thus both pullbacks admit a section exactly for even \(d\), and the two untwisted controls admit sections at every degree. This identifies the two monodromy representations and their fixed-point tests. The arithmetic base change corresponds to a cover of the context graph in this comparison.

## Where the comparison fails as a probability model

Keep the graph and use the isotropic family

\[
P_\eta(a,b\mid x,y)=\frac{1+\eta(-1)^{a+b+xy}}4,\qquad 0\le\eta\le1 .
\]

Each marginal is \(1/2\), and the CHSH value in this orientation is \(4\eta\). Every pair of outcomes has positive probability as soon as \(\eta<1\). The support then admits all global bit assignments, even for some distributions that admit no joint probability measure with the required marginals.

| \(\eta\) | \(S\) | Global assignments compatible with the support | Classification |
|---|---:|---:|---|
| \(1/2\) | \(2\) | \(16\) | Local boundary along this family |
| \(3/5\) | \(12/5\) | \(16\) | Quantum and Bell-nonlocal |
| \(3/4\) | \(3\) | \(16\) | No-signaling and post-quantum |
| \(1\) | \(4\) | \(0\) | PR box and nontrivial parity cover |

The local point at \(\eta=1/2\) satisfies all CHSH inequalities in Fine’s joint-distribution test. For the quantum point, the Bell state \((|00\rangle+|11\rangle)/\sqrt2\) with Alice’s observables \(Z,X\) and Bob’s \((Z+X)/\sqrt2,(Z-X)/\sqrt2\) gives \(\eta=1/\sqrt2\). Mixing that distribution with uniform noise gives \(\eta=3/5\). The \(\eta=3/4\) point exceeds Tsirelson’s \(2\sqrt2\). These three full-support cases separate existence of a support assignment, existence of a joint distribution with the required weights, and quantum realizability. [Fine](https://doi.org/10.1103/PhysRevLett.48.291) · [Tsirelson](https://doi.org/10.1007/BF00417500)

## A quantum parity control

With \(I\) the single-qubit identity and \(X,Y,Z\) the Pauli matrices, use the Peres–Mermin square

\[
\begin{matrix}
X\otimes I & I\otimes X & X\otimes X\\
I\otimes Y & Y\otimes I & Y\otimes Y\\
X\otimes Y & Y\otimes X & Z\otimes Z
\end{matrix}.
\]

The three operators in any row or column commute. The context products are \(+I\) on the two-qubit space for the three rows and the first two columns, and \(-I\) for the last column. Multiplying the six target signs gives \(-1\), while nine context-independent scalar assignments would count each assigned sign twice and give \(+1\). Consequently the sum of the six sign-corrected product expectations is at most \(4\) for mixtures of scalar assignments and equals \(6\) in the ideal quantum model. The two-qubit representation supplies the compatible contexts and their products. This benchmark tests whether an arithmetic proposal supplies comparable operator relations. [Mermin](https://doi.org/10.1103/PhysRevLett.65.3373) · [Cleve–Mittal, binary constraint-system games](https://arxiv.org/abs/1209.2729)

There is also a restricted no-go result. If a proposed realization takes all its observables from the complex unital \(*\)-algebra generated by a single finite-order unitary Frobenius operator, they all commute. For commuting dichotomic observables \(O_j\), the products \(\prod_j(I+s_j O_j)/2\) of the individual spectral projections define a joint measurement. A positive, normalized state then gives a joint probability distribution for every context. Such a realization satisfies CHSH and the scalar Peres–Mermin bound, so a candidate with this restriction fails before fitting any probabilities.

## Operator control from a Hecke modification

Fix \(L_0=\mathbb F_3[\![t]\!]^2\). Lattices \(L\) with \(tL_0\subset L\subset L_0\) and \(\dim_{\mathbb F_3}(L_0/L)=1\) have relative position \((1,0)\) for the inclusion. They correspond to lines \(L/tL_0\) in \(\mathbb F_3^2\). The set of modifications of this type at the chosen lattice is therefore \(\mathbb P^1(\mathbb F_3)=\{\infty,0,1,-1\}\). This uses a local Hecke fiber, the modification data that enter a shtuka. [Lafforgue, §5](https://arxiv.org/abs/1803.03791)

The fractional linear maps \(u:z\mapsto-1/z\) and \(v:z\mapsto(z+1)/(z-1)\) act by the double transpositions \((\infty\ 0)(1\ {-1})\) and \((\infty\ 1)(0\ {-1})\). They generate a Klein four group that acts freely and transitively on the four modifications. Choose \(\infty\) as the origin and \(u,v\) as axes to identify the points with \(V=\mathbb F_2^2\).

Use the complex Hilbert space of functions on the four points with counting inner product. For \(w\in V\) and \(\chi\in V^*\), translation \(T_w f(z)=f(z+w)\) and character multiplication \(D_\chi f(z)=(-1)^{\chi(z)}f(z)\) obey

\[
D_\chi T_w=(-1)^{\chi(w)}T_wD_\chi .
\]

The axis translations give \(X\otimes I\) and \(I\otimes X\). The dual character multipliers give \(Z\otimes I\) and \(I\otimes Z\). On each axis, \(iXZ=Y\) supplies the remaining Pauli operator. These are the operators used in the square above, with their commutation signs following from character evaluation. The local modifications supply the four basis labels and the symmetry used here. The complex Hilbert space and Born probability rule are inputs, and the choice of origin and axes fixes the tensor factorization.

**Base-change test.** On \(\mathbb P^1(\mathbb F_{3^d})\), the map \(u\) fixes both roots of \(z^2=-1\) exactly when \(d\) is even. At a fixed point \(p\), a diagonal sign operator \(D\) acts on \(\delta_p\) by \(\pm1\) and \(T_u\delta_p=\delta_p\). Thus \(DT_u=-T_uD\) is impossible on the full space of functions in even degree. The original four rational points form an invariant orbit in every extension. Extending their functions by zero preserves the translation action and realizes the original Weyl relations on that subspace. The three nonidentity translations are conjugate in \(\mathrm{PGL}_2(\mathbb F_3)\), which acts on the original four points as \(S_4\). Each translation therefore acts without fixed points for odd \(d\), and every orbit gives a copy of the construction after choosing an origin. In even degree, the rank-one obstruction disappears while the full-space operator obstruction appears. This provides a concrete check against treating the two arithmetic constructions as one invariant.

## Verification and next gate

Finite enumeration checked all sixteen edge labelings against all sixteen vertex assignments. Each of the eight even labelings had two global assignments, and the eight odd labelings had none. Direct arithmetic in \(\mathbb F_9\) checked the two roots, their Frobenius swap, and the two fixed points of each nontrivial projective translation. Rational arithmetic checked normalization, marginals and the tabulated CHSH values. Enumerating the \(2^9=512\) scalar assignments for Peres–Mermin gave zero satisfying all six contexts and a maximum witness of \(4\). In the Hecke control, the projective action and the four translation–character commutation signs were checked, and the resulting operators gave the required product in all six contexts.

The [[finite-hecke-composition-test]] follows up with exact chain composition and shared-endpoint states under a fixed projection rule.

The descent comparison runs from arithmetic descent and Bell support to the same finite group action at the scale of a rank-one shtuka and a two-setting Bell test. The Hecke control goes from a different arithmetic object to a finite operator algebra. To connect them, look for a construction that respects arithmetic pullback and composition of modifications. Specify its map on operators and states before evaluating a held-out context. Use CHSH and a multipartite context as composition checks. Reject a proposed realization that stays commutative, permits PR-strength CHSH values while claiming quantum realizability, or chooses separate rules for different targets. See [[foundations-obstruction-map]], [[universe-zero-constraint-search]] and [[plausibility-register]].

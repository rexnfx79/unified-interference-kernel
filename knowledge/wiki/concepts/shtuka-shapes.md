---
type: concept
title: Shtuka Shapes and What They Preserve
tags: [p-adic, primes, spectral]
related: [absolute-shtukas, foundations-obstruction-map, shtuka-bell-descent-test, trace-formula-bridge-ladder]
status: established
created: 2026-12-10
updated: 2026-12-10
island: true
bridge_tags: [p-adic, primes, spectral]
approach: arithmetic
plausibility: established
---

# Shtuka Shapes and What They Preserve

A global \(G\)-shtuka over a curve \(X/\mathbb F_q\) has a \(G\)-bundle on \(X\times S\), legs given by sections into the curve, and a comparison with the pullback of the bundle by Frobenius on the parameter scheme \(S\). The comparison is an isomorphism away from the graphs of the legs. One can also keep a sequence of intermediate modifications. For \(G=\mathrm{GL}_n\), this is bundle and lattice geometry, so “shape” needs a specified invariant. [Vincent Lafforgue, ICM survey, §§5 and 7](https://arxiv.org/abs/1803.03791)

| Meaning of shape | What it measures | What remains to be specified |
|---|---|---|
| Relative position at a leg | A dominant coweight labels the double coset of the local modification. For \(\mathrm{GL}_n\) it is the ordered list of powers of a local parameter in Smith normal form. | The actual lattices, intermediate modifications, and Frobenius data. |
| Newton type of a local shtuka | The slopes of the underlying isocrystal for \(\mathrm{GL}_n\), or the Newton point attached to the Frobenius-twisted conjugacy class for split reductive \(G\). | The integral lattice and its position under Frobenius. |
| Geometry of the moduli stack | How objects vary, stratify, and compose as leg positions and modification types vary. Geometric Satake relates convolution of sheaves on the affine Grassmannian to tensor products of dual-group representations. | A choice of cohomology and operators for a spectral question. |
| Shape of a Kisin module with tame descent data | In a specified presentation, a tuple of extended affine Weyl group elements records the Iwahori double cosets of partial Frobenius matrices. | The chosen presentation and the module within the shape stratum. |

Sources for the distinctions in the table. [Hartl–Viehmann, §3](https://arxiv.org/abs/0810.0821) · [Lafforgue, §7](https://arxiv.org/abs/1803.03791) · [Le, Le Hung and Levin, Definition 3.2.11](https://arxiv.org/abs/1610.04819)

## What the invariants forget

**Composition at one leg.** Write \(D=\mathrm{diag}(t,1)\) and \(D'=\mathrm{diag}(1,t)\) over \(k((t))\). Both have relative position \((1,0)\) with respect to \(\mathrm{GL}_2(k[\![t]\!])\). The two products \(DD\) and \(DD'\) have positions \((2,0)\) and \((1,1)\), respectively. The two input shapes therefore leave the output shape undetermined. A composition rule has to keep track of how the intermediate lattices fit, as the convolution correspondence does.

**Relative position versus Newton slopes.** Take the equal-characteristic Frobenius \(\sigma\) acting on coefficients and fixing \(t\). In the convention \(\Phi=b\sigma\), compare

\[
b_1=\begin{pmatrix}t&0\\0&1\end{pmatrix}, \qquad
b_2=\begin{pmatrix}0&t\\1&0\end{pmatrix}.
\]

Both Frobenius matrices have relative position \((1,0)\), since they differ by a right-hand permutation matrix. The first has slopes \(0,1\). For the second, \((b_2\sigma)^2=t\sigma^2\), so both slopes are \(1/2\). This is an explicit case where the same Hodge type allows different Newton types. [Hartl–Viehmann, §3](https://arxiv.org/abs/0810.0821)

**Descent with no legs.** Two rank-one shtukas with everywhere invertible Frobenius can become isomorphic over a quadratic extension while remaining distinct over the base field. The leg data are empty in both cases. Their difference is detected by Frobenius acting on the possible isomorphisms. [[shtuka-bell-descent-test]] computes the twist and its behavior under base change.

## Compare the same four modifications in three descriptions

Take four successive index-\(q\) modifications at one leg of a rank-two lattice over \(k[\![t]\!]\), with \(k=\mathbb F_q\). Fix the starting lattice \(L_0\) and an endpoint \(L\) of shape \((a,b)\), where \(a+b=4\) and \(a\ge b\).

- **Bruhat–Tits tree.** The homothety classes of rank-two lattices are vertices, and each index-\(q\) step is an edge. The distance from the start to the endpoint is \(a-b\). At fixed depth the pair \((a,b)\) can be recovered from the distance and the depth. In general the tree forgets the common scaling of both exponents. [Lattices over a local field](https://openmaths.org/courses/NT-ADL/NT-ADL-11.html)
- **Springer fiber.** On \(L_0/L\), multiplication by \(t\) is nilpotent with Jordan blocks of sizes \(a,b\). Intermediate lattices become complete flags preserved by that operator, and every such flag lifts to a chain. Thus the fiber of chains has the geometry of a Springer fiber. Its irreducible components over an algebraic closure are indexed by standard Young tableaux of shape \((a,b)\), with zero parts omitted. [Haines, minuscule convolution fibers](https://arxiv.org/abs/math/0501504) · [Fresse, Springer fiber components](https://arxiv.org/abs/1004.4839)
- **Geometric Satake and angular momentum.** Minuscule convolution becomes the tensor power of the two-dimensional standard representation. The multiplicity of the channel of highest weight \((a,b)\) equals the number of those tableaux. On restriction to \(\mathrm{SU}(2)\) the spin is \((a-b)/2\). The determinant factor on the \(\mathrm{GL}_2\) side keeps the shift shared by the two exponents. [Mirković and Vilonen](https://arxiv.org/abs/math/0401222)

| Endpoint shape | Tree distance | Chains to that endpoint over \(\mathbb F_q\) | Geometric components / tensor multiplicity |
|---|---:|---:|---:|
| \((4,0)\) | 4 | \(1\) | 1 |
| \((3,1)\) | 2 | \(3q+1\) | 3 |
| \((2,2)\) | 0 | \(2q^2+3q+1\) | 2 |

The point counts were checked with the exact enumerator in [[finite-hecke-composition-test]] over the prime fields of orders \(2,3,5,7\). At \(q=3\), the three counts are \(1,10,28\). The leading coefficients \(1,3,2\) match the component counts, so the field-size dependence and the tensor channels can be compared in the same example. The tree describes distance, the fiber describes the family of paths, and the tensor decomposition describes how that family contributes to a representation. A full shtuka also includes Frobenius descent. The pair of Frobenius matrices above illustrates why composition geometry alone leaves the Newton type undetermined.

The comparison with quasicrystal diffraction is methodological. A projection can preserve a channel or support while losing amplitude information. The exact comparison for the Hecke model is with the flag fiber and its cohomology. To bring in the quantum construction from [[finite-hecke-composition-test]], test whether a map from the fiber's geometry or its symmetry to the endpoint operators predicts which phase information can be recovered. Point counts and component multiplicities give distinct inputs for that test. [Baake and Grimm on the role of the projection window](https://arxiv.org/abs/2004.03256)

## Which parts transfer across fields

- **Function-field spectral construction.** Lafforgue uses cohomology of moduli of \(G\)-shtukas and fusion of legs to construct excursion operators and recover global Langlands parameters from the automorphic side. This is a concrete arithmetic-to-spectral construction. Its operator algebra and spectral data have a specified arithmetic meaning. [Lafforgue, §§7–8](https://arxiv.org/abs/1803.03791)
- **Mixed-characteristic local theory.** Fargues–Scholze use modifications of \(G\)-bundles on the Fargues–Fontaine curve to build local parameter and cohomological constructions. Their local framework supplies a comparison target for a prospective global theory. [Fargues–Scholze, especially Chapters III and IX](https://arxiv.org/abs/2102.13459)
- **Absolute theory.** Scholze’s global sketch asks for a geometry connecting cohomology across primes. The December 2026 announcement gives a separate research lead. [[absolute-shtukas]] records the available evidence and the checks a proposed definition must pass. [Scholze, ICM survey, §9](https://www.math.uni-bonn.de/people/scholze/Rio.pdf)

[[shtuka-bell-descent-test]] works through both the descent comparison and a finite operator realization. In the latter, the \((1,0)\) modification fiber for \(\mathrm{GL}_2\) over \(\mathbb F_3\) is the projective line with four points. Its translations and characters realize the Peres–Mermin operator relations after specifying a Hilbert space. [[foundations-obstruction-map]] records which aspects of this construction still need comparison maps.

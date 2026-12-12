---
type: query
title: Finite Hecke Composition and Shared Endpoints
tags: [p-adic, qm, information]
related: [shtuka-shapes, shtuka-bell-descent-test, foundations-obstruction-map, universe-zero-constraint-search, plausibility-register]
status: open
created: 2026-12-10
updated: 2026-12-10
---

# Finite Hecke Composition and Shared Endpoints

Matching the intermediate lattice passes the arithmetic composition checks. Matching final lattices across several chains also gives a source for quantum correlations when the common endpoint is projected coherently. With an endpoint record, the same branch amplitudes give a separable state. The conditional construction passes several Bell witnesses but fails the requirement that adding and tracing out a party preserve the smaller preparation. See [[shtuka-bell-descent-test]] for the four-point observables.

## Rules used for every tested depth and party count

Each step takes an index-q sublattice of the current rank-two lattice over the power series ring with residue field of prime order q. The choices are the q+1 lines of the current lattice modulo t. Sequential composition matches the intermediate lattice and counts all paths. Independent legs use products of the path sets.

For the quantum test fix q=3. Let c_e(v) be the number of paths from the original lattice to endpoint e that start with first line v. For m legs, match their final lattices. The amplitude for a tuple of first lines and its common endpoint is the product of the m counts c_e(v). The endpoint-labelled vector is normalized once. Project the endpoint register onto the uniform superposition of endpoints, before any measurement settings are chosen, and condition on success. This adds the endpoint amplitudes coherently. The reported success probability is relative to the normalized endpoint-labelled state. Counting paths as amplitudes and using this projection are supplied quantum rules. The arithmetic supplies the paths and the equal-endpoint relation.

Three controls use the same first-line observables. Retaining the endpoint and tracing out its register gives a positive mixture of product states, since the vector at fixed e is a tensor power of c_e. Dephasing the conditional state gives a diagonal mixture. Independent paths give a product preparation. The CHSH and odd-party Mermin witnesses use the same preselected logical qubit in the four-point space at every depth. The fixed CHSH settings are Alice's Z and X and Bob's (Z+X)/√2 and (Z−X)/√2. Mermin uses the real part of the product of X+iY on every party.

## Results

At depth 2 the scalar lattice tL₀ is reached by four paths, one through each first line. Twelve other endpoints each have one path. Each first line leads to three of those twelve. The coherently projected amplitude for an m-tuple is 1 plus 3 when all m labels agree, and 1 otherwise. The Mermin score is

> 1 + 60(2^(m−1) − 1)/(4^m + 60).

In particular the three-party score is **76/31** against the local bound **2**. The retained, fully dephased, and independent controls score **16/19**, **0**, and **1**. The conditional projection succeeds with probability **31/247**. If the endpoint measurement outcome is ignored, the local statistics reproduce the retained control. The complementary outcome therefore has score **11/18**, since the two outcome-conditioned scores average to 16/19. Fixed CHSH at depth 2 is **34√2/19**.

The complete fixed-setting sweep ran to depth 12 over F₃, with 797,161 distinct endpoints and 16,777,216 paths at the last depth. The comparisons with the local bounds use exact rational arithmetic or a squared CHSH comparison.

| Witness | Local bound | Depths exceeding the bound |
|---|---:|---|
| CHSH | 2 | 1–7 |
| Mermin, three parties | 2 | 1–5 |
| Mermin, five parties | 4 | 1, 3, 5 |
| Mermin, seven parties | 8 | 1, 3, 5 |

The three-party projection probability falls from 1/4 at depth 1 to about 7.49×10⁻⁶ at depth 12. A nonviolation in the table only concerns the given settings. A separate, adapted-axis bipartite diagnostic exceeds 2 at all twelve depths. In fact, for every positive finite depth the first-line pair amplitude matrix has a common diagonal value d and off-diagonal value o by the simultaneous action of PGL₂(F₃) on the four first lines. The squared differences of two first-line profiles sum to 2(d−o)>0 because a primitive endpoint can have a unique path through just one of those lines. Therefore X⊗X has expectation 1 and Z⊗Z has expectation b>0. Choosing Bob's axes proportional to X±bZ gives CHSH 2√(1+b²). These adapted axes depend on the state and are separate from the fixed-setting sweep.

## Composition failure and scope

At depth 2 the two-party preparation has ⟨XX⟩=1 and ⟨ZZ⟩=15/19. In the three-party preparation, tracing out the third party instead gives ⟨XXI⟩=22/31 and ⟨ZZI⟩=15/31. Each preparation obeys no-signaling across its own measurement settings. The failure is consistency across preparations with different party counts. A single composition rule for independently supplied systems would need to account for this difference or satisfy the restriction test. The endpoint projection also supplies a global operation. The result is a finite quantum realization, with no physical mechanism supplying that operation from local geometry.

## Follow-up with one fixed three-leg source

A direct two-leg preparation with ⟨XX⟩=1 and ⟨ZZ⟩=15/19 cannot be the marginal of a three-leg state on every pair. On three legs, X⊗I⊗X and Z⊗Z⊗I anticommute and square to the identity. The sum of the squares of their expectations is at most one, since the norm of a real linear combination is the Euclidean norm of its coefficients. The proposed pair moments would exceed this bound. This is a structural obstruction to extending that pair, independent of the choice of endpoint projection.

For the new sweep, start with one three-leg preparation at each depth. Obtain every pair by tracing out the third system. Keep the same endpoints, lattice counts, initial state, and local axes throughout. Compare four endpoint operations.

| Endpoint operation | Success at depth 2 | Mermin at depth 2 | Depths with Mermin > 2, through depth 12 |
|---|---:|---:|---|
| Project uniformly over all endpoints | 31/247 | 76/31 | 1–5 |
| Project uniformly within each Smith shape and keep the shape record | 67/76 | 76/67 | 1, 3 |
| Project uniformly over only the primitive shape (depth, 0) | 3/76 | 4 | 1–12 |
| Keep a full endpoint record | 1 | 16/19 | None |

The shape projection is one operation. Its success projector is the sum of the orthogonal rank-one projectors onto the uniform endpoint vector in each Smith shape. The shape record removes phase coherence between distinct shapes. At depth 12 its success probability is approximately 0.836, while the primitive branch succeeds with probability approximately 1.39×10⁻²⁵. Each primitive endpoint has a unique path through one first line. The four first lines occur equally often by symmetry, so the projected primitive branch is the equal coherent diagonal state at every positive depth. Its witness value of 4 follows even beyond the sweep. This describes postselection relative to the normalized three-leg source, with the endpoint measurement performed before the Bell settings.

**Pair result.** None of the unannounced pairs violated CHSH in any mode at depths 1–12. At depth 2, the maximum over traceless projective measurements on the chosen logical qubit has squared CHSH value 2836/961 for the global projection and 16420/4489 for the shape projection. Both are below 4. The three legs are permutation-symmetric in each mode. For any two Bob settings, the symmetric third leg supplies the result of the other setting in a joint measurement. The two Bob outcomes together have a distribution independent of Alice's setting. Taking that pair as the hidden variable and Alice's conditional response supplies a CHSH-local model with the correct pair marginals. This argument applies to any fixed pair measurement choice with two Bob settings.

**Announced-outcome control.** On the primitive branch, measure the third leg in X and announce its outcome before choosing the pair settings. The two outcomes are equally likely and give ⟨XX⟩=+1 or −1, respectively, with ⟨ZZ⟩=1 in both cases. Outcome-dependent relabeling gives CHSH 2√2. Averaging the two branches recovers the unannounced pair. The comparison identifies which classical record must remain accessible to use the pair correlation.

Run `python3 -m foundations.hecke_source` for the follow-up sweep and `python3 -m unittest foundations.test_hecke foundations.test_hecke_source` for the combined tests. The follow-up tests check explicit partial traces, exact probabilities by shape, the anticommutation bound, equality of the three pair experiments, and reconstruction of the unannounced pair by averaging announced outcomes.

## Reproduction

Run `python3 -m foundations.hecke` and `python3 -m unittest foundations.test_hecke -v` from the repository root. Arithmetic checks cover prime residue fields 2, 3, 5 and 7. Independent tests compare raw polynomial matrices by the submodules they generate, check endpoint counts and path multiplicities by elementary divisors, and compare products grouped through intermediate lattices. The probability tables are cross-checked against direct tensor projectors for all 27 Pauli contexts at depths 1–3. The held-out checks cover extra depths, larger party counts, and the failed preparation restriction. See [[plausibility-register]] for verdicts.

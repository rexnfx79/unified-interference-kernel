# Assumptions and controls

## AC-02

| Item | Supplied | Verified or derived |
|---|---|---|
| Arithmetic | Standard local additive characters with negative sign at the real place, finite rational slices \(a=k/N,\ b\in\mathbb Z\) | Exact cancellation, unique local normalization at fixed real character on the slice, and the order of the phase defect after removing places |
| Representation | Complex Hilbert spaces with counting inner products, shift and modulation operators, tensor products | Exact local Weyl relations, commuting diagonal generators, and their joint eigenspaces |
| Constraints | Impose both diagonal generators as \(+1\) constraints. For several copies, distinguish simultaneous collective constraints from separate constraints on every copy. | One-copy sector is a line. Collective constraints can leave local noncommuting observables in the sector. The finite line has no nonzero \(L^2(\mathbb A_\mathbb Q)\) analogue invariant under unit translation. |
| Bell control | Quantum states, Born probabilities, tensor factors interpreted as laboratories, selected Pauli and rotated measurements | \(2\sqrt2\) for a chosen coherent state, \(\sqrt2\) for the counting-basis dephased control, and \(\sqrt2\) for a different coherent state satisfying the same collective constraints |

The finite slice gives exact phase identities. The experiments do not prescribe a physical preparation process or a correspondence between arithmetic places and physically separated laboratories. The symmetry argument for local Pauli measurements is distinct from operational no-signaling supplied by the tensor-product model.

## AC-01

The point set consists of integers of even \(p\)-adic valuation. The value at zero is set to zero, and every point has unit weight. The diffraction is that of this unweighted Dirac comb. The periodic approximants replace the unresolved residue class \(0\bmod p^D\) by zero. Changing the origin multiplies the Fourier amplitudes by phases and leaves the diffraction intensities invariant. Claims about identifying the prime assume the valuation-parity family and its integer lattice scale.

## AC-02. Hecke rule for the relative state

- Use the established four first lines over \(\mathbb F_3\), in the order of the lattice enumerator. Identify them with binary relative labels \(000,110,101,011\), respectively. Keep the collective Bell factor of the three-copy model fixed.
- For each allowed endpoint pair \((e,f)\), add \(c_e(u)c_f(v)\) to the amplitude with relative labels \((u,v)\). Count each pair once in each specified correspondence and normalize the final vector once. This rule supplies coherent addition. Keep the Born rule and the same \(X_1X_2,\ Z_1Z_3\) measurements and fixed rotated CHSH settings from AC-02.
- First compare exact endpoint equality at depths 1–8 with matching only Smith shapes and with permutations of the right-hand endpoints within each shape. The shuffle preserves both sides' endpoint profiles and their incidence counts within each pair of shapes. Exhaust all 24 shuffles at depth 1 and draw 512 uniformly sampled permutations for each other case with seed 20261210. Compare absolute CHSH scores using exact squared values.
- Hold out the two-step correspondences at depths \(2\to4\) and \(3\to5\). Separate scalar dilation \(f=te\) from the index-nine sublattices \(f\subset e\) with cyclic quotient. Predict the amplitude matrices by the radial walk recurrence before comparing them with the lattice enumeration. Repeat the shape and shuffle controls on these relations.
- A direct correspondence distinguishes geometry from the controls only to the extent that the specified endpoint pairing changes the result with the same measurements. Agreement with an old preparation after normalization is a degeneracy of this readout. The result is a state construction inside a supplied finite quantum model.

## AC-02. Complete endpoint measurement

- Use the same branch-labelled state, relative basis and CHSH axes as in the Hecke selection test. Sweep equal matches at depths 1–8 and the existing scalar and cyclic relations at \(2\to4\) and \(3\to5\).
- Record both endpoint shapes and the difference of the two leading directions in the Klein four group when both are present. Within each such block measure the four characters of the common leading direction. The profiles within each direction class have the same amplitudes, so their equal superposition is the only populated vector for that direction. A block with two central lattices has one populated vector.
- Announce the outcome before settings. Compare discarding the record, applying the character phase on Alice, and additionally translating Bob by the recorded difference. Average signed CHSH over all outcomes in each protocol, including those below the classical bound. Also record the original uniform-projection success probability.
- For the control with independent endpoint choices, keep the same probability for each pair of Smith shapes. Within that pair choose the endpoints independently, then apply the same joint measurement and corrections. Distinguish comparisons of this supplied instrument from claims about arithmetic alone or preparation by local operations.

## AC-02. Separate endpoint measurements

- Keep the coherent Hecke source, fixed logical CHSH axes, and unused collective Bell factor. Use the same equal-depth and two-step cases as in the complete endpoint test.
- Each lab measures its own endpoint orbit under the established Klein four subgroup and its own Fourier character within that orbit. Use the group action to fix the local coordinates. Both labs can announce their local records before settings. The protocol never measures the pair's actual direction difference.
- Use the parity of the sum of the two announced characters to correct the sign of \(XX\). Compare a phase-only protocol, a direction sign from the orbit pair's allowed edges, and the exact best Pauli signs conditioned on both local records. The optimum is scoped to these Fourier measurements and fixed CHSH axes. Keep every outcome in every comparison.
- Compare with independent endpoints at the same Smith-shape probabilities and the same source after complete dephasing in its endpoint basis. For the dephasing sweep keep the Pauli signs chosen for the coherent case. Break ties and fill in zero-probability coherent outcomes by the geometry sign.
- After the original \(45^\circ\) comparison, run a second fixed-angle check. Take Bob's axes proportional to \(X\pm (3/7)Z\), using the depth-2 equal match's previously determined \(ZZ=3/7\) as the only calibration. Use this slope across the entire sweep. Separately record the mathematical ceiling when the angle may vary with the known source and stays fixed across its announced outcomes.

## AC-02. Forgetting intermediate lattices

- Start with complete index-three flags of fixed initial and final lattices. Compare normalized forgetting of any one intermediate lattice with its adjoint, and test whether the simultaneous lossless subspace is one line per endpoint. Compare it with the uniform diagonal mixture of flags in that fiber.
- For composition, fix the depth-four scalar endpoint \(t^2L_0\), the endpoint of Smith type \((3,1)\) represented by \(\mathrm{diag}(t^3,t)L_0\), and the primitive type \((4,0)\) as a unique-path control. Compare forgetting directly and through the depth-two midpoint. Test both unit weight on each midpoint and weights inherited from its number of refinements.
- Keep the old coherent and endpoint-dephased relative sources with exactly the same path profiles and endpoint probabilities. Local history operations that fix the endpoint act within blocks. For an operation that can mix endpoints, use the unweighted parent-child incidence and its adjoint, with the earlier equal, scalar and cyclic relations at depths 2 and 3. Compare its first and second moments on both sources, on the left alone and on both sides together. A sharp-eigenvalue test is a candidate additional constraint, with zero variance required.

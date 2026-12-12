# Arithmetic Crystal Hypothesis

> Reality may possess an underlying, timeless mathematical order whose different realizations produce arithmetic, geometric and quantum structures. Physical space, time and matter may be properties of those realizations rather than components of the original structure.

This is the philosophical proposal. The research objective is to decide specific claims about maps, operators, states and observables. The current test asks which local Weyl measurements remain possible after imposing an adelic compatibility condition. See the [wiki outline](../../knowledge/wiki/synthesis/arithmetic-crystal-hypothesis.md).

| Experiment | Fixed question | Status and stopping condition |
|---|---|---|
| AC-02 | Which local Weyl operators survive a diagonal phase constraint, and what could select the relative state? | The collective test permits local noncommutation. A Hecke correspondence now selects a relative state in the supplied model. Shape-only matching gives a product state, and scalar dilation gives the same state as equal matching at the intermediate depth. [Composition results](../../knowledge/wiki/queries/hecke-relative-state-selection.md) |
| AC-01 | Which features of valuation-parity order does diffraction preserve? | Exact correlations and Bragg intensities checked for \(p=2,3,5,7\). The spectrum identifies the prime within this family and loses the translation. A finite noisy reconstruction benchmark remains open. |
| AC-03 | Can a boundary observable recover an unknown bulk feature? | Deferred. The test must specify distinct bulk candidates and a common forward map before choosing a boundary statistic. |
| AC-04 | What correlations follow from a specified arithmetic realization and its allowed observables? | AC-02 supplies a finite CHSH control within quantum mechanics. A candidate derivation must independently select a state, admissible operations, and the rule for comparing subsystems. |
| AC-05 | Does an arithmetic transformation intertwine a separately defined physical evolution? | Deferred. Require an intertwiner and an independent rule for fixing scale and relating discrete to continuous parameters. |

The absolute-shtuka watch is recorded in the [arithmetic geometry notebook](../../knowledge/wiki/concepts/absolute-shtukas.md). This program keeps the [earlier finite Hecke results](../../knowledge/wiki/queries/finite-hecke-composition-test.md) as controls.

The [complete endpoint measurement](../../knowledge/wiki/queries/hecke-endpoint-measurement.md) compares all announced outcomes. Its fully corrected signal can be reproduced by independent endpoints with the same Smith-shape frequencies.

The [local endpoint readout](../../knowledge/wiki/queries/local-hecke-endpoint-readout.md) removes the joint direction measurement. With coherent cyclic matching and a slope calibrated on the depth-2 equal match, the \(3\to5\) case violates CHSH using every outcome. The independent and dephased controls stay within the bound.

The [forgetting test](../../knowledge/wiki/queries/hecke-forgetting-and-coherence.md) pivots to the arithmetic composition. Inherited refinement counts give an exactly composable normalization. The Hilbert-space lossless condition selects a line for each fixed endpoint, leaving coherence between endpoints free.

## Reproduction

Run from the repository root with Python 3. The experiments use only the standard library.

    python3 -m foundations.arithmetic_crystal.experiments.ac02_adelic_phases
    python3 -m foundations.arithmetic_crystal.experiments.ac02_hecke_relative
    python3 -m foundations.arithmetic_crystal.experiments.ac02_endpoint_measurement
    python3 -m foundations.arithmetic_crystal.experiments.ac02_local_endpoint_measurement
    python3 -m foundations.arithmetic_crystal.experiments.ac02_hecke_descent
    python3 -m foundations.arithmetic_crystal.experiments.ac01_padic_order
    python3 -m unittest foundations.arithmetic_crystal.test_experiments foundations.arithmetic_crystal.test_hecke_relative foundations.arithmetic_crystal.test_endpoint_measurement foundations.arithmetic_crystal.test_local_endpoint_measurement foundations.arithmetic_crystal.test_hecke_descent

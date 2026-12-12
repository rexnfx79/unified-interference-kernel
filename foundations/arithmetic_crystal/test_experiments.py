"""Exact cross-checks for AC-01 and AC-02, with no numerical tolerances."""

from fractions import Fraction
from itertools import combinations, product
from math import gcd
import unittest

from foundations.arithmetic_crystal.experiments import ac01_padic_order as order
from foundations.arithmetic_crystal.experiments import ac02_adelic_phases as phases


class AdelicTests(unittest.TestCase):
    def test_fractional_parts(self):
        self.assertEqual(
            phases.local_turns(Fraction(1, 6)),
            {"inf": Fraction(-1, 6), 2: Fraction(1, 2), 3: Fraction(2, 3)},
        )
        for denominator in range(1, 41):
            for numerator in range(-40, 41):
                rational = Fraction(numerator, denominator)
                turns = phases.local_turns(rational)
                self.assertEqual(sum(turns.values()).denominator, 1)
                for p, turn in turns.items():
                    if p != "inf":
                        self.assertTrue(0 <= turn < 1)
                        self.assertNotEqual((rational - turn).denominator % p, 0)

    def test_direct_local_operator_actions(self):
        for n in (2, 3, 4, 6, 8, 9, 12, 30):
            for numerator, frequency in product(range(n), repeat=2):
                local = phases.places(n)
                combined = 0
                for place in local.values():
                    expected = place.phase(place.translate(0, numerator), frequency, n)
                    for label in range(place.size):
                        # M T first translates the basis label; T M first phases it.
                        mt = place.phase(place.translate(label, numerator), frequency, n)
                        tm = place.phase(label, frequency, n)
                        self.assertEqual((mt - tm) % n, expected)
                    combined += expected
                self.assertEqual(combined % n, 0)

    def test_deletion_and_normalization_controls(self):
        for n in (2, 6, 12, 18, 30, 210):
            local = phases.places(n)
            prime_names = [name for name in local if name != "inf"]
            for size in range(1, len(prime_names) + 1):
                for deleted in combinations(prime_names, size):
                    exponent = phases.commutator_exponent(n, omit=deleted)
                    expected_order = 1
                    for prime in deleted:
                        expected_order *= local[prime].size
                    self.assertEqual(n // gcd(n, exponent), expected_order)
            compatible = [
                units for units in product(*(range(local[p].size) for p in prime_names))
                if (-1 + sum(local[p].phase_weight * a for p, a in zip(prime_names, units))) % n == 0
            ]
            self.assertEqual(compatible, [tuple(local[p].shift_unit for p in prime_names)])

    def test_crt_coordinates_and_joint_state(self):
        for n in (2, 3, 4, 6, 8, 9, 12, 30):
            finite = {name: place for name, place in phases.places(n).items() if name != "inf"}
            for labels in product(*(range(place.size) for place in finite.values())):
                local = dict(zip(finite, labels))
                y = phases.finite_label(n, local)
                self.assertEqual({p: place.translate(0, y) for p, place in finite.items()}, local)
                shifted = {p: place.translate(local[p], 1) for p, place in finite.items()}
                self.assertEqual(phases.finite_label(n, shifted), (y + 1) % n)
            for mode, difference in product(range(n), repeat=2):
                state = phases.joint_eigenvector(n, mode, difference)
                self.assertEqual(len(state), n)
                translated = {((x + 1) % n, (y + 1) % n): exponent
                              for (x, y), exponent in state.items()}
                self.assertEqual(translated, {label: (value + mode) % n for label, value in state.items()})
                self.assertEqual({(y - x) % n for x, y in state}, {difference})

    def test_invariant_sector_and_local_pauli_operators(self):
        for p in (2, 3, 5, 7):
            self.assertEqual(phases.invariant_relative_pairs(p, 1), 0)
            self.assertEqual(phases.invariant_relative_pairs(p, 2), 0 if p == 2 else (p - 1)**2)
            dimension, radical = p**2, p if p == 3 else 1
            self.assertEqual(phases.invariant_relative_pairs(p, 3),
                             (dimension - radical) * (dimension - p))

        x_global = (1, 1, 1, 1, 1, 1)
        x_relative = (1, 1, 0, 0, 0, 0)
        z_relative = (1, 0, 1, 0, 0, 0)
        admissible = {bits for bits in product((0, 1), repeat=6) if sum(bits) % 2 == 0}
        self.assertEqual(len(admissible) // 2, 16)

        def shift(bits, mask):
            return tuple(a ^ b for a, b in zip(bits, mask))

        def sign(bits, mask):
            return (-1)**sum(a * b for a, b in zip(bits, mask))

        for bits in admissible:
            self.assertIn(shift(bits, x_relative), admissible)
            self.assertEqual(sign(shift(bits, x_global), z_relative), sign(bits, z_relative))
            self.assertEqual(sign(shift(bits, x_relative), z_relative), -sign(bits, z_relative))

    def test_local_bell_measurements_and_dephased_control(self):
        for args in ((6, (3,), (1,)), (2, (1, 1, 0), (1, 0, 1))):
            coherent = phases.qubit_correlations(*args)
            dephased = phases.qubit_correlations(*args, dephased=True)
            self.assertEqual(coherent, {"XX": 1, "XZ": 0, "ZX": 0, "ZZ": 1})
            self.assertEqual(dephased, {"XX": 0, "XZ": 0, "ZX": 0, "ZZ": 1})
            # Squared CHSH is rational for the fixed rotated axes.
            self.assertEqual(2 * (coherent["XX"] + coherent["ZZ"])**2, 8)
            self.assertEqual(2 * (dephased["XX"] + dephased["ZZ"])**2, 2)

    def test_two_coherent_states_with_same_collective_constraints(self):
        labels = ((0, 0, 0), (1, 1, 1))
        all_labels = tuple(product((0, 1), repeat=3))

        def collective_and_relative(x):
            parity = sum(x) % 2
            return parity, tuple(bit ^ parity for bit in x)

        self.assertEqual(len({collective_and_relative(x) for x in all_labels}), len(all_labels))
        self.assertEqual({collective_and_relative(x)[1] for x in labels}, {(0, 0, 0)})
        for source_labels in (labels, all_labels):
            basis = {x + x for x in source_labels}
            self.assertEqual({(-1)**sum(bits) for bits in basis}, {1})
            self.assertEqual({tuple(1 ^ bit for bit in bits) for bits in basis}, basis)
        restricted = phases.qubit_correlations(2, (1, 1, 0), (1, 0, 1), labels=labels)
        self.assertEqual(restricted, {"XX": 0, "XZ": 0, "ZX": 0, "ZZ": 1})


class OrderTests(unittest.TestCase):
    def test_aperiodicity_and_correlation(self):
        for p, depth in ((2, 9), (3, 6), (5, 5), (7, 4)):
            cell = order.periodic_approximant(p, depth)
            for h in (0, 1, 2, p, 2*p, p**2, p**3):
                exact = order.pair_correlation(h, p)
                self.assertLessEqual(abs(exact - order.finite_correlation(cell, h)), Fraction(2, len(cell)))
                if h > 0:
                    witness = p**(order.valuation(h, p) + 1)
                    self.assertNotEqual(order.indicator(witness, p), order.indicator(witness + h, p))

    def test_amplitudes_against_exact_cyclotomic_counts(self):
        for p, depth in ((2, 9), (3, 6), (5, 5), (7, 4)):
            cell = order.periodic_approximant(p, depth)
            for power in range(1, depth + 1):
                denominator = p**power
                block = p**(power - 1)
                counts = [sum(cell[k::denominator]) for k in range(denominator)]
                # At a primitive root, each coefficient block represents a
                # multiple of 1 + z**block + ... + z**((p-1)*block).
                recovered = counts[0] - counts[block]
                counts[0] -= recovered
                for k in range(block):
                    self.assertEqual(len(set(counts[k::block])), 1)
                finite = Fraction(recovered, len(cell))
                self.assertLessEqual(abs(finite - order.fourier_amplitude(Fraction(1, denominator), p)),
                                     Fraction(1, len(cell)))
            unsupported = next(q for q in (2, 3) if q != p)
            self.assertEqual(order.fourier_amplitude(Fraction(1, unsupported), p), 0)


if __name__ == "__main__":
    unittest.main()

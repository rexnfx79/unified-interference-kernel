"""Checks for completeness, feed-forward and non-identifiability of endpoint data."""

from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

from foundations.arithmetic_crystal.experiments import ac02_endpoint_measurement as measurement
from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import (
    chsh_coefficient, relative_moments, symmetric_matrix, two_step_matches, weighted_amplitude_matrix,
)
from foundations.hecke import LABELS, ROOT, dot, endpoint_profiles


def equal_case(depth):
    profiles = endpoint_profiles(depth, 3)
    return measurement.classify_matches(profiles, profiles, ((end, end) for end in profiles))


def two_step_case(depth, *, scalar):
    left = endpoint_profiles(depth, 3)
    right = endpoint_profiles(depth + 2, 3)
    return measurement.classify_matches(left, right, two_step_matches(left, scalar=scalar))


def reduced_purity(matrix):
    return Fraction(sum(dot(row, other)**2 for row, other in product(matrix, repeat=2)),
                    measurement.matrix_norm(matrix)**2)


class EndpointMeasurementTests(unittest.TestCase):
    def test_leading_line_from_lattice(self):
        for direction, lattice in enumerate(ROOT.children(3)):
            self.assertEqual(measurement.endpoint_class(lattice).direction, direction)
        for depth in range(1, 9):
            for lattice, profile in endpoint_profiles(depth, 3).items():
                shape, direction = measurement.endpoint_class(lattice)
                if shape[0] == shape[1]:
                    self.assertIsNone(direction)
                    self.assertEqual(len(set(profile)), 1)
                else:
                    self.assertEqual([u for u in LABELS if profile[u] == max(profile)], [direction])
                    self.assertEqual(len({profile[u] for u in LABELS if u != direction}), 1)

    def test_complete_measurement_recovers_retained_endpoint_average(self):
        cases = [equal_case(d) for d in (1, 2, 3, 4)]
        cases += [two_step_case(d, scalar=s) for d, s in product((2, 3), (True, False))]
        for counts, left, right in cases:
            outcomes = measurement.measure_endpoint(counts, left, right)
            total = measurement.branch_mass(counts, left, right)
            self.assertEqual(sum(outcome.weight for outcome in outcomes), total)
            direct = 0
            for (first, second), count in counts.items():
                left_profile, right_profile = left[first], right[second]
                matrix = weighted_amplitude_matrix({(left_profile, right_profile): 1})
                direct += count * measurement.matrix_norm(matrix) * chsh_coefficient(matrix)
            raw, _, aligned = measurement.all_outcome_score(outcomes)
            self.assertEqual(raw, direct / total)
            self.assertEqual(aligned, measurement.aligned_prediction(counts, left, right))
            for outcome in outcomes:
                self.assertEqual(relative_moments(outcome.corrected_matrix(align=True))["XX"], 1)

    def test_aligned_ensemble_equals_independent_control(self):
        cases = [equal_case(d) for d in (2, 3, 5)]
        cases += [two_step_case(d, scalar=s) for d, s in product((2, 3), (True, False))]
        for counts, left, right in cases:
            matched = measurement.measure_endpoint(counts, left, right)
            independent_counts = measurement.independent_with_same_shapes(counts)
            self.assertEqual(measurement.branch_mass(counts, left, right),
                             measurement.branch_mass(independent_counts, left, right))
            independent = measurement.measure_endpoint(independent_counts, left, right)
            self.assertEqual(measurement.corrected_mixture(matched, align=True),
                             measurement.corrected_mixture(independent, align=True))
            self.assertEqual(measurement.all_outcome_score(independent)[1], 1)

    def test_primitive_phase_recovery_and_nonprimitive_spectra(self):
        data = equal_case(2)
        primitive = [outcome for outcome in measurement.measure_endpoint(*data)
                     if outcome.shapes[0] == (2, 0)]
        self.assertEqual({outcome.mode for outcome in primitive}, set(LABELS))
        total = measurement.branch_mass(*data)
        for outcome in primitive:
            self.assertEqual(outcome.corrected_matrix(align=True), symmetric_matrix(1, 0))
            self.assertEqual(outcome.weight / total, Fraction(3, 28))

        nonprimitive = {outcome.mode: outcome for outcome in measurement.measure_endpoint(*equal_case(3))
                        if outcome.shapes[0] == (2, 1)}
        zero_mode, other_mode = (nonprimitive[k].corrected_matrix(align=True) for k in (0, 1))
        self.assertEqual(reduced_purity(zero_mode), Fraction(49**4 + 3 * 9**4, (49**2 + 3 * 9**2)**2))
        self.assertEqual(reduced_purity(other_mode), Fraction(2 * 21**4 + 2 * 9**4, (2 * 21**2 + 2 * 9**2)**2))
        self.assertNotEqual(reduced_purity(zero_mode), reduced_purity(other_mode))

    def test_local_fourier_readouts_combine_by_xor_for_equal_matching(self):
        # One orbit at the nonprimitive shape (2,1), with first-line counts
        # (4,1,1,1) up to translation. Local projections each contribute 1/2.
        profiles = [tuple(4 if g == label else 1 for label in LABELS) for g in LABELS]
        direct = Counter()
        for a, b in product(LABELS, repeat=2):
            matrix = tuple(tuple(sum(
                measurement.character(a, g) * measurement.character(b, g)
                * profiles[g][u] * profiles[g][v] for g in LABELS
            ) for v in LABELS) for u in LABELS)
            direct[a ^ b, matrix] += Fraction(measurement.matrix_norm(matrix), 16)
        matched = measurement.measure_endpoint(*equal_case(3))
        expected = {(outcome.mode, outcome.matrix): outcome.weight
                    for outcome in matched if outcome.shapes[0] == (2, 1)}
        self.assertEqual(direct, expected)

    def test_resolved_scores_break_uniform_score_degeneracy(self):
        equal = equal_case(3)
        scalar = two_step_case(2, scalar=True)
        cyclic = two_step_case(3, scalar=False)
        self.assertEqual(measurement.uniform_success(*equal), Fraction(271, 3700))
        self.assertEqual(measurement.all_outcome_score(measurement.measure_endpoint(*equal))[2],
                         Fraction(302, 185))
        self.assertEqual(measurement.all_outcome_score(measurement.measure_endpoint(*scalar))[2],
                         Fraction(31, 22))
        _, phase, aligned = measurement.all_outcome_score(measurement.measure_endpoint(*cyclic))
        self.assertLess(phase**2, 2)
        self.assertEqual(aligned, Fraction(11938, 7591))
        self.assertGreater(aligned**2, 2)


if __name__ == "__main__":
    unittest.main()

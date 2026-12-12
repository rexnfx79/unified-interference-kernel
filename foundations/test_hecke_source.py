"""Tests for the fixed-source marginals and shape-resolved projections."""

from fractions import Fraction
from itertools import combinations, product
import unittest

from foundations.hecke import SharedEndpoint, endpoint_profiles
from foundations.hecke_source import (
    ShapeProjection, announce_third_x, anticommutation_bound, pair_chsh,
)


class SourceTests(unittest.TestCase):
    def test_pair_moments_against_explicit_partial_trace(self):
        for depth in range(1, 5):
            state = SharedEndpoint(endpoint_profiles(depth, 3), 3)
            pair_labels = list(product(range(4), repeat=2))
            matrix = {
                (left, right): Fraction(sum(
                    state.amplitudes[(*left, k)] * state.amplitudes[(*right, k)]
                    for k in range(4)
                ), state.coherent_norm)
                for left, right in product(pair_labels, repeat=2)
            }
            self.assertEqual(sum(matrix[labels, labels] for labels in pair_labels), 1)
            self.assertEqual(sum(matrix[labels, (labels[0] ^ 1, labels[1] ^ 1)]
                                 for labels in pair_labels), state.moment("XXI"))
            self.assertEqual(sum(matrix[labels, labels] * (-1)**sum(labels)
                                 for labels in pair_labels), state.moment("ZZI"))

    def test_depth_two_projection_probabilities_and_scores(self):
        profiles = endpoint_profiles(2, 3)
        source = SharedEndpoint(profiles, 3)
        shapes = ShapeProjection(profiles)
        primitive, probability = shapes.branches[(2, 0)]
        self.assertEqual(source.projection_probability(), Fraction(31, 247))
        self.assertEqual(shapes.success, Fraction(67, 76))
        self.assertEqual(shapes.mermin(), Fraction(76, 67))
        self.assertEqual(probability, Fraction(3, 76))
        self.assertEqual(primitive.mermin(), 4)
        self.assertEqual(pair_chsh(source.moment, 0, 1),
                         (Fraction(2738, 961), Fraction(2836, 961)))
        self.assertEqual(pair_chsh(shapes.moment, 0, 1), (2, Fraction(16420, 4489)))

    def test_no_go_and_pair_bounds(self):
        for depth in range(1, 9):
            profiles = endpoint_profiles(depth, 3)
            separate = SharedEndpoint(profiles, 2)
            fixed = SharedEndpoint(profiles, 3)
            shapes = ShapeProjection(profiles)
            primitive, _ = shapes.branches[depth, 0]

            self.assertGreater(separate.moment("XX")**2 + separate.moment("ZZ")**2, 1)
            for moment in (fixed.moment, shapes.moment, primitive.moment):
                self.assertLessEqual(anticommutation_bound(moment), 1)
                results = {pair_chsh(moment, i, j) for i, j in combinations(range(3), 2)}
                self.assertEqual(len(results), 1)
                fixed_squared, best_squared = results.pop()
                self.assertLessEqual(fixed_squared, best_squared)
                self.assertLessEqual(best_squared, 4)
            self.assertLessEqual(fixed.projection_probability(), shapes.success)
            self.assertLessEqual(shapes.success, 1)

    def test_announcement_localizes_pair_without_changing_unannounced_average(self):
        profiles = endpoint_profiles(3, 3)
        primitive, _ = ShapeProjection(profiles).branches[3, 0]
        branches = [announce_third_x(primitive.moment, s) for s in (-1, 1)]
        self.assertEqual([p for p, _ in branches], [Fraction(1, 2), Fraction(1, 2)])
        self.assertEqual([moment("XXI") for _, moment in branches], [-1, 1])
        for _, moment in branches:
            self.assertEqual(pair_chsh(moment, 0, 1)[1], 8)
        for a, b in product("IXYZ", repeat=2):
            axes = a + b + "I"
            self.assertEqual(sum(p * moment(axes) for p, moment in branches),
                             primitive.moment(axes))


if __name__ == "__main__":
    unittest.main()

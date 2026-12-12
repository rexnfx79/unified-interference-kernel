"""Independent checks for the Hecke rule on the adelic relative state."""

from fractions import Fraction
from itertools import product
from math import factorial
import unittest

from foundations.arithmetic_crystal.experiments import ac02_hecke_relative as relative
from foundations.arithmetic_crystal.experiments.ac02_adelic_phases import RELATIVE_SHIFT, RELATIVE_SIGN
from foundations.hecke import LABELS, SharedEndpoint, endpoint_profiles


def embedded_state(matrix):
    """Each relative amplitude lifts to a two-element orbit of six-bit labels."""
    return {
        tuple(bit ^ s for bit in left + right): matrix[u][v]
        for u, left in enumerate(relative.RELATIVE_LABELS)
        for v, right in enumerate(relative.RELATIVE_LABELS)
        for s in (0, 1)
    }


def embedded_moment(state, axes):
    norm = sum(amplitude**2 for amplitude in state.values())
    numerator = 0
    for basis, amplitude in state.items():
        target = []
        sign = 1
        for axis, label in zip(axes, (basis[:3], basis[3:])):
            if axis == "X":
                target.extend(bit ^ mask for bit, mask in zip(label, RELATIVE_SHIFT))
            else:
                target.extend(label)
                sign *= (-1)**sum(bit * mask for bit, mask in zip(label, RELATIVE_SIGN))
        numerator += amplitude * state.get(tuple(target), 0) * sign
    return Fraction(numerator, norm)


class RelativeStateTests(unittest.TestCase):
    def test_embedded_constraints_and_measurements(self):
        matrices = (
            relative.symmetric_matrix(1, 0),
            relative.symmetric_matrix(28, 10),
            ((1, 4, 1, 2), (3, 2, 0, 1), (1, 3, 1, 4), (4, 0, 1, 1)),
        )
        for matrix in matrices:
            state = embedded_state(matrix)
            self.assertEqual({tuple(bit ^ 1 for bit in basis): value for basis, value in state.items()},
                             state)
            self.assertTrue(all(sum(basis) % 2 == 0 for basis in state))
            self.assertEqual(
                {"".join(axes): embedded_moment(state, axes) for axes in product("XZ", repeat=2)},
                relative.relative_moments(matrix),
            )

    def test_equal_matches_against_existing_source_and_tree(self):
        for depth in range(1, 6):
            profiles = endpoint_profiles(depth, 3)
            earlier = SharedEndpoint(profiles, 2)
            blocks = relative.match_blocks(profiles, profiles, ((end, end) for end in profiles))
            matrix = relative.matched_matrix(blocks)
            self.assertEqual(matrix, tuple(tuple(earlier.amplitudes[u, v] for v in LABELS)
                                           for u in LABELS))
            self.assertEqual(matrix, relative.symmetric_matrix(*relative.tree_entries(2 * depth - 2)))
            self.assertEqual(relative.chsh_squared(matrix), 2 * earlier.chsh_coefficient()**2)

    def test_shape_control_and_shuffle_counts(self):
        profiles = endpoint_profiles(3, 3)
        blocks = relative.match_blocks(profiles, profiles, ((end, end) for end in profiles))
        matched = relative.matched_matrix(blocks)
        coarse = relative.shape_only_matrix(blocks)

        def marginals(matrix):
            return tuple(map(sum, matrix)), tuple(map(sum, zip(*matrix)))

        self.assertEqual(len({value for row in coarse for value in row}), 1)
        self.assertEqual(relative.chsh_squared(coarse), 2)
        shuffles = list(relative.shuffled_matrices(blocks, samples=12))
        self.assertEqual(len(shuffles), 12)
        self.assertTrue(any(matrix != matched for matrix in shuffles))
        for matrix in shuffles:
            self.assertEqual(marginals(matrix), marginals(matched))

    def test_predicted_composition_and_branch_multiplicities(self):
        predictions = {2: ((28, 10), (120, 57)), 3: ((232, 97), (1164, 570))}
        for depth, (central_entries, cyclic_entries) in predictions.items():
            left = endpoint_profiles(depth, 3)
            right = endpoint_profiles(depth + 2, 3)
            matrices = []
            for scalar, entries in ((True, central_entries), (False, cyclic_entries)):
                pairs = tuple(relative.two_step_matches(left, scalar=scalar))
                self.assertEqual(len(pairs), len(left) * (1 if scalar else 12))
                self.assertEqual(len(set(pairs)), len(pairs))
                blocks = relative.match_blocks(left, right, pairs)
                model = relative.two_step_prediction(depth, scalar=scalar)
                self.assertEqual(model, relative.symmetric_matrix(*entries))
                self.assertEqual(relative.matched_matrix(blocks), model)
                self.assertEqual(relative.chsh_squared(relative.shape_only_matrix(blocks)), 2)
                matrices.append(model)
            central, cyclic = matrices
            self.assertEqual(central, relative.symmetric_matrix(*relative.tree_entries(2 * depth)))
            all_two_steps = tuple(tuple(4 * central[u][v] + cyclic[u][v] for v in LABELS)
                                  for u in LABELS)
            expected = SharedEndpoint(right, 2)
            self.assertEqual(all_two_steps, tuple(tuple(expected.amplitudes[u, v] for v in LABELS)
                                                 for u in LABELS))

    def test_exact_shuffles_at_depth_one_and_two(self):
        profiles = endpoint_profiles(1, 3)
        blocks = relative.match_blocks(profiles, profiles, ((end, end) for end in profiles))
        scores = [relative.chsh_squared(matrix) for matrix in relative.shuffled_matrices(blocks)]
        self.assertEqual(len(scores), factorial(4))
        self.assertEqual(sum(score >= 8 for score in scores), 2)

        distribution = relative.depth_two_shuffle_distribution()
        self.assertEqual(distribution.total(), factorial(12))
        observed = relative.chsh_squared(relative.symmetric_matrix(4, 1))
        self.assertEqual(max(distribution), observed)
        self.assertEqual(Fraction(distribution[observed], distribution.total()), Fraction(1, 184800))
        violations = sum(count for score, count in distribution.items() if score > 4)
        self.assertEqual(Fraction(violations, distribution.total()), Fraction(5743, 184800))


if __name__ == "__main__":
    unittest.main()

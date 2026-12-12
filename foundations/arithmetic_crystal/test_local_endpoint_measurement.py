"""Checks for the two local Fourier measurements and their controls."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
import unittest

from foundations.arithmetic_crystal.experiments import ac02_endpoint_measurement as joint
from foundations.arithmetic_crystal.experiments import ac02_local_endpoint_measurement as local
from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import two_step_matches
from foundations.hecke import LABELS, endpoint_profiles


def relations():
    for depth in range(1, 9):
        profiles = endpoint_profiles(depth, 3)
        yield profiles, profiles, tuple((e, e) for e in profiles)
    for depth in (2, 3):
        left, right = (endpoint_profiles(n, 3) for n in (depth, depth + 2))
        for scalar in (True, False):
            yield left, right, tuple(two_step_matches(left, scalar=scalar))


def cyclic_case(depth):
    left, right = (endpoint_profiles(n, 3) for n in (depth, depth + 2))
    return local.local_blocks(left, right, two_step_matches(left, scalar=False))


class LocalEndpointTests(unittest.TestCase):
    def test_group_and_orbit_coordinates(self):
        def multiply(a, b):
            return tuple(tuple(sum(a[i][k] * b[k][j] for k in (0, 1)) % 3
                               for j in (0, 1)) for i in (0, 1))

        for a, b in product(LABELS, repeat=2):
            left = multiply(local.TO_FIRST_LINE[a], local.TO_FIRST_LINE[b])
            right = local.TO_FIRST_LINE[a ^ b]
            self.assertIn(left, [tuple(tuple(s * x % 3 for x in row) for row in right)
                                 for s in (1, -1)])
        for depth in range(1, 9):
            orbits = defaultdict(list)
            for endpoint, info in joint.endpoint_classes(endpoint_profiles(depth, 3))[0].items():
                orbits[local.orbit_key(endpoint, info)].append(info.direction)
            for (shape, _), directions in orbits.items():
                self.assertCountEqual(directions, [None] if shape[0] == shape[1] else LABELS)

    def test_local_and_joint_phase_only_agree_on_all_cases(self):
        for left, right, pairs in relations():
            blocks, left_vectors, right_vectors = local.local_blocks(left, right, pairs)
            counts, expected_left, expected_right = joint.classify_matches(left, right, pairs)
            self.assertEqual(local.class_counts(blocks), counts)
            self.assertEqual((left_vectors, right_vectors), (expected_left, expected_right))
            scores = local.score_local_readout(blocks, left_vectors, right_vectors)
            _, previous_phase, after_joint_alignment = joint.all_outcome_score(
                joint.measure_endpoint(counts, left_vectors, right_vectors)
            )
            self.assertEqual(scores.phase, previous_phase)
            self.assertLessEqual(scores.optimal, after_joint_alignment)

    def test_cyclic_blocks_and_precalibrated_angle(self):
        blocks, left, right = cyclic_case(3)
        opposite = [block for block in blocks if block.left_shape == (2, 1)
                    and block.right_shape == (3, 2)]
        self.assertEqual(len(opposite), 1)
        self.assertEqual(blocks[opposite[0]], 1)
        self.assertEqual(opposite[0].directions,
                         frozenset((u, v) for u, v in product(LABELS, repeat=2) if u != v))
        scores = local.score_local_readout(blocks, left, right)
        self.assertEqual(scores[:3], (Fraction(8518, 7591), Fraction(10228, 7591),
                                      Fraction(21005, 15182)))
        self.assertLess(scores.optimal**2, 2)
        def at_calibrated_angle(score):
            return local.rotated_chsh_squared(1, score - 1, local.CALIBRATED_SLOPE)

        self.assertLess(at_calibrated_angle(scores.phase), 4)
        self.assertGreater(at_calibrated_angle(scores.geometry), 4)
        self.assertEqual(at_calibrated_angle(scores.optimal), Fraction(528011381, 115246562))

        earlier = local.score_local_readout(*cyclic_case(2))
        z = earlier.optimal - 1
        self.assertEqual(2 * z / (1 - z**2), Fraction(54285, 128132))
        self.assertLess(Fraction(54285, 128132), local.CALIBRATED_SLOPE)
        self.assertLess(at_calibrated_angle(earlier.optimal), 4)
        self.assertGreater(local.rotated_chsh_squared(1, earlier.optimal - 1, earlier.optimal - 1), 4)

    def test_independent_and_dephased_controls(self):
        for left, right, pairs in relations():
            blocks, left_vectors, right_vectors = local.local_blocks(left, right, pairs)
            independent_blocks = local.independent_blocks(blocks)
            mass = joint.branch_mass(local.class_counts(blocks), left_vectors, right_vectors)
            independent_mass = joint.branch_mass(local.class_counts(independent_blocks), left_vectors, right_vectors)
            self.assertEqual(mass, independent_mass)
            independent = local.score_local_readout(independent_blocks, left_vectors, right_vectors)
            self.assertEqual(independent.optimal, 1)
            source = local.score_local_readout(blocks, left_vectors, right_vectors)
            for slope in (1, local.CALIBRATED_SLOPE):
                self.assertLessEqual(
                    local.rotated_chsh_squared(source.dephased_xx, source.dephased_zz, slope), 4
                )

    def test_dephasing_visibility(self):
        source = local.score_local_readout(*cyclic_case(3))
        slope = local.CALIBRATED_SLOPE
        self.assertEqual((source.dephased_xx, source.dephased_zz), (0, Fraction(4419, 15182)))

        def mixed_score_squared(eta):
            xx = eta + (1 - eta) * source.dephased_xx
            zz = eta * (source.optimal - 1) + (1 - eta) * source.dephased_zz
            return local.rotated_chsh_squared(xx, zz, slope)

        self.assertLess(mixed_score_squared(Fraction(9265, 10000)), 4)
        self.assertGreater(mixed_score_squared(Fraction(9266, 10000)), 4)
        self.assertAlmostEqual(local.coherence_threshold(source, slope), 0.9265035, places=7)


if __name__ == "__main__":
    unittest.main()

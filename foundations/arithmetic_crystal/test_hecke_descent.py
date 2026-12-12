"""Cross-check forgetting, path components, and endpoint return moments."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
import unittest

from foundations.arithmetic_crystal.experiments import ac02_hecke_descent as descent
from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import two_step_matches
from foundations.hecke import ROOT, Lattice, advance, dot, endpoint_profiles


class ForgettingTests(unittest.TestCase):
    def test_local_flag_moves_in_several_residue_fields(self):
        for q in (2, 3, 5):
            for flags in descent.flag_fibers(4, q).values():
                self.assertEqual(list(descent.local_components(flags).values()), [len(flags)])
                for i in (1, 2, 3):
                    for group in descent.local_fibers(flags, i):
                        flag = group[0]
                        parent = flag[i - 1]
                        returned = Lattice(parent.a + 1, parent.b + 1, q * parent.r)
                        self.assertEqual(len(group), q + 1 if flag[i + 1] == returned else 1)

    def test_unit_midpoint_breaks_composition_in_two_nontrivial_fibers(self):
        expected = {
            Lattice(2, 2): {Fraction(1, 208): 16, Fraction(1, 13): 12},
            Lattice(3, 1): {Fraction(1, 16): 8, Fraction(1, 4): 2},
            Lattice(4, 0): {Fraction(1): 1},
        }
        for endpoint, entries in expected.items():
            flags = descent.flag_fibers(4, 3)[endpoint]
            direct, with_counts, unit_midpoints = descent.midpoint_comparison(flags)
            self.assertEqual(direct, with_counts)
            self.assertEqual(Counter(weight for _, weight in unit_midpoints.values()), entries)
            self.assertEqual(unit_midpoints == direct, len(flags) == 1)
            uniform = dict.fromkeys(flags, Fraction(1, len(flags)))
            self.assertEqual(descent.classical_round_trip(uniform, with_counts), uniform)
            self.assertEqual(descent.classical_round_trip(uniform, unit_midpoints) == uniform,
                             len(flags) == 1)

    def test_weighted_forgetting_composes_at_other_cuts(self):
        flags = descent.flag_fibers(4, 3)[Lattice(2, 2)]
        source = dict.fromkeys(flags, 1)
        for indices in combinations(range(1, 4), 2):
            middle, first = descent.forget(source, lambda h: (h[0], *(h[i] for i in indices), h[-1]))
            for position, index in enumerate(indices, 1):
                _, second = descent.forget(middle, lambda h: (h[0], h[position], h[-1]))
                _, direct = descent.forget(source, lambda h: (h[0], h[index], h[-1]))
                self.assertEqual(direct, descent.compose_forgetting(first, second))


def explicit_equal_return(profiles, dephased):
    """Apply the two-lab operation directly to kets in the small depth-two example."""
    children = {parent: tuple(parent.children(3)) for parent in ROOT.children(3)}
    parents = {end: tuple(p for p, ends in children.items() if end in ends) for end in profiles}
    source = {
        (e, e, a, b): u * v
        for e, profile in profiles.items()
        for (a, u), (b, v) in product(enumerate(profile), repeat=2)
        if u and v
    }
    states = [source]
    if dephased:
        by_endpoint = defaultdict(dict)
        for label, amplitude in source.items():
            by_endpoint[label[0]][label] = amplitude
        states = by_endpoint.values()

    norm = first = second = 0
    for state in states:
        down = Counter()
        for (e, f, a, b), amplitude in state.items():
            for p, q in product(parents[e], parents[f]):
                down[p, q, a, b] += amplitude
        up = Counter()
        for (p, q, a, b), amplitude in down.items():
            for e, f in product(children[p], children[q]):
                up[e, f, a, b] += amplitude
        norm += sum(amplitude**2 for amplitude in state.values())
        first += sum(amplitude**2 for amplitude in down.values())
        second += sum(amplitude**2 for amplitude in up.values())
    mean = Fraction(first, norm)
    return descent.Moments(mean, Fraction(second, norm) - mean**2)


class ReturnObservableTests(unittest.TestCase):
    def test_return_moments_against_explicit_kets(self):
        profiles = endpoint_profiles(2, 3)
        kernel = descent.parent_return(2, 3)
        moments = descent.return_moments(profiles, profiles, {(e, e) for e in profiles}, kernel, kernel)
        for result, dephased in zip(moments, (False, True)):
            self.assertEqual(result, explicit_equal_return(profiles, dephased))
        self.assertEqual(tuple(result.mean for result in moments), (Fraction(79, 7), Fraction(67, 7)))

    def test_cyclic_coherent_first_moment_by_parent_fibers(self):
        for depth, expected in ((2, Fraction(1845, 517)), (3, Fraction(143511, 30364))):
            left = endpoint_profiles(depth, 3)
            right = endpoint_profiles(depth + 2, 3)
            matches = set(two_step_matches(left, scalar=False))
            mass = sum(dot(left[e], left[e]) * dot(right[f], right[f]) for e, f in matches)
            down = defaultdict(lambda: [0] * 4)
            for parent in advance({ROOT: 1}, depth - 1, 3):
                for e in parent.children(3):
                    for f in right:
                        if (e, f) in matches:
                            vector = down[parent, f]
                            for u, count in enumerate(left[e]):
                                vector[u] += count
            mean = Fraction(sum(dot(vector, vector) * dot(right[f], right[f])
                                for (_, f), vector in down.items()), mass)
            self.assertEqual(mean, expected)
            coherent, _ = descent.return_moments(left, right, matches, descent.parent_return(depth, 3),
                                                {f: {f: 1} for f in right})
            self.assertEqual(coherent.mean, expected)

    def test_cyclic_witness_and_sharp_value_failure(self):
        for depth in (2, 3):
            left = endpoint_profiles(depth, 3)
            right = endpoint_profiles(depth + 2, 3)
            kernel = descent.parent_return(depth, 3)
            right_return = descent.parent_return(depth + 2, 3)
            relations = (
                (left, {(e, e) for e in left}, kernel, False),
                (right, set(two_step_matches(left, scalar=True)), right_return, False),
                (right, set(two_step_matches(left, scalar=False)), right_return, True),
            )
            for profiles, matches, both, cyclic in relations:
                identity = {f: {f: 1} for f in profiles}
                coherent, dephased = descent.return_moments(left, profiles, matches, kernel, identity)
                self.assertEqual(coherent.mean > dephased.mean, cyclic)
                if not cyclic:
                    self.assertEqual(coherent, dephased)
                self.assertGreater(min(coherent.variance, dephased.variance), 0)
                coherent, dephased = descent.return_moments(left, profiles, matches, kernel, both)
                self.assertGreater(coherent.mean, dephased.mean)
                self.assertGreater(min(coherent.variance, dephased.variance), 0)


if __name__ == "__main__":
    unittest.main()

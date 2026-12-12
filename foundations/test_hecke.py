"""Independent arithmetic checks and exact quantum controls for the Hecke rule."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod
import unittest

from foundations.hecke import (
    LABELS, ROOT, Lattice, SharedEndpoint, advance, endpoint_profiles, mermin_local_bound,
)


def expected_shape_table(depth, q):
    """Count paths to one endpoint by removing order-q subgroups of its quotient."""
    previous = {(0, 0): 1}
    for size in range(1, depth + 1):
        current = {}
        for short in range(size // 2 + 1):
            long = size - short
            if short == 0:
                count = 1
            elif long == short:
                count = (q + 1) * previous[long, short - 1]
            else:
                count = previous[long - 1, short] + q * previous[long, short - 1]
            current[long, short] = count
        previous = current
    return {
        (long, short): (
            1 if long == short else (q + 1) * q**(long - short - 1),
            count,
        )
        for (long, short), count in previous.items()
    }


def raw_and_canonical_f3_endpoints(depth):
    """Multiply raw polynomial matrices, then identify endpoints by their elements.

    No normal-form reduction or lattice recurrence is used here. All polynomials
    live in F3[t]/t**depth, with the t**depth lattice in every endpoint.
    """
    zero = (0,) * depth
    one = (1,) + zero[1:]
    t = (0, 1) + zero[2:] if depth > 1 else zero
    scalars = tuple(product(range(3), repeat=depth))

    def add(a, b):
        return tuple((x + y) % 3 for x, y in zip(a, b))

    def multiply(a, b):
        return tuple(sum(a[i] * b[k - i] for i in range(k + 1)) % 3 for k in range(depth))

    def compose(left, right):
        return tuple(tuple(add(multiply(row[0], right[0][j]), multiply(row[1], right[1][j]))
                           for j in range(2)) for row in left)

    def signature(matrix):
        columns = tuple(zip(*matrix))
        multiples = [
            [(multiply(a, col[0]), multiply(a, col[1])) for a in scalars]
            for col in columns
        ]
        return frozenset((add(x0, y0), add(x1, y1))
                         for (x0, x1), (y0, y1) in product(*multiples))

    generators = [((one, zero), (zero, t))]
    generators.extend(((t, (c,) + zero[1:]), (zero, one)) for c in range(3))
    counts = defaultdict(lambda: [0] * 4)
    for path in product(LABELS, repeat=depth):
        matrix = ((one, zero), (zero, one))
        for step in path:
            matrix = compose(matrix, generators[step])
        counts[signature(matrix)][path[0]] += 1
    canonical = {}
    for (a, b, r), profile in endpoint_profiles(depth, 3).items():
        polynomials = (tuple(int(i == a) for i in range(depth)),
                       tuple(r // 3**i % 3 for i in range(depth)),
                       tuple(int(i == b) for i in range(depth)))
        left, upper, right = polynomials
        key = signature(((left, upper), (zero, right)))
        if key in canonical:
            raise AssertionError("Two canonical lattices gave the same submodule")
        canonical[key] = profile
    return {key: tuple(profile) for key, profile in counts.items()}, canonical


def projector_probability(state, axes, outcomes):
    """Independent application of projectors, with a dyadic scale kept outside."""
    vector = state.amplitudes
    for party, (axis, outcome) in enumerate(zip(axes, outcomes)):
        projected = defaultdict(complex)
        for labels, amplitude in vector.items():
            projected[labels] += amplitude
            sign = (-1)**(labels[party] & 1)
            if axis == "Z":
                projected[labels] += outcome * sign * amplitude
            else:
                flipped = labels[:party] + (labels[party] ^ 1,) + labels[party + 1:]
                scalar = 1 if axis == "X" else 1j * sign
                projected[flipped] += outcome * scalar * amplitude
        vector = projected
    norm = sum(int(a.real)**2 + int(a.imag)**2 for a in vector.values())
    return Fraction(norm, 4**state.parties * state.coherent_norm)


class LatticeTests(unittest.TestCase):
    def test_shape_and_multiplicity_across_fields(self):
        for q, depth_limit in ((2, 10), (3, 10), (5, 6), (7, 5)):
            counts = {ROOT: 1}
            for depth in range(1, depth_limit + 1):
                with self.subTest(q=q, depth=depth):
                    counts = advance(counts, 1, q)
                    shapes = defaultdict(Counter)
                    for endpoint, count in counts.items():
                        shapes[endpoint.shape(q)][count] += 1
                        self.assertLess(endpoint.r, q**endpoint.a)
                    self.assertEqual(sum(counts.values()), (q + 1)**depth)
                    expected = {shape: {count: endpoints} for shape, (endpoints, count)
                                in expected_shape_table(depth, q).items()}
                    self.assertEqual(shapes, expected)

    def test_all_groupings_of_three_blocks(self):
        def compose(prefix, steps, q):
            composition = Counter()
            for middle, left_count in prefix.items():
                for end, right_count in advance({middle: 1}, steps, q).items():
                    composition[end] += left_count * right_count
            return composition

        for q in (2, 3, 5):
            for a, b, c in product(range(3), repeat=3):
                direct = advance({ROOT: 1}, a + b + c, q)
                left = compose(compose(advance({ROOT: 1}, a, q), b, q), c, q)
                right = compose(advance({ROOT: 1}, a, q), b + c, q)
                self.assertEqual(direct, left)
                self.assertEqual(direct, right)

    def test_raw_matrices_agree_on_first_line_profiles(self):
        for depth in (1, 2, 3):
            raw, canonical = raw_and_canonical_f3_endpoints(depth)
            self.assertEqual(raw, canonical)

    def test_two_step_fiber_counts(self):
        profiles = endpoint_profiles(2, 3)
        self.assertEqual(len(profiles), 13)
        self.assertEqual(profiles[Lattice(1, 1)], (1, 1, 1, 1))
        profiles_without_central = Counter(profile for profile in profiles.values() if sum(profile) == 1)
        self.assertEqual(
            profiles_without_central,
            {tuple(int(j == i) for j in LABELS): 3 for i in LABELS},
        )


class QuantumTests(unittest.TestCase):
    def test_benchmarks_and_controls(self):
        self.assertEqual([mermin_local_bound(n) for n in (3, 5, 7)], [2, 4, 8])
        first = endpoint_profiles(1, 3)
        self.assertEqual(SharedEndpoint(first, 2).chsh_coefficient(), 2)
        self.assertEqual(SharedEndpoint(first, 3).mermin(), 4)
        self.assertEqual(SharedEndpoint(first, 5).mermin(), 16)
        second = endpoint_profiles(2, 3)
        state = SharedEndpoint(second, 3)
        self.assertEqual(state.mermin(), Fraction(76, 31))
        self.assertEqual(state.projection_probability(), Fraction(31, 247))
        self.assertEqual(state.mermin(mode="retained"), Fraction(16, 19))
        self.assertEqual(state.mermin(mode="dephased"), 0)
        self.assertEqual(state.mermin(mode="independent"), 1)
        self.assertEqual(SharedEndpoint(second, 2).chsh_coefficient(), Fraction(34, 19))

    def test_probabilities_against_projectors(self):
        for depth in (1, 2, 3):
            state = SharedEndpoint(endpoint_profiles(depth, 3), 3)
            for axes in product("XYZ", repeat=3):
                calculated = state.probabilities(axes)
                direct = {outcomes: projector_probability(state, axes, outcomes)
                          for outcomes in calculated}
                self.assertEqual(calculated, direct)

    def test_normalization_no_signaling_and_relabeling(self):
        profiles = endpoint_profiles(3, 3)
        state = SharedEndpoint(profiles, 3)
        relabeled = SharedEndpoint({key: tuple(p[j ^ 1] for j in LABELS)
                                    for key, p in profiles.items()}, 3)
        self.assertEqual(state.mermin(), relabeled.mermin())
        for mode in ("coherent", "retained", "independent", "dephased"):
            tables = {axes: state.probabilities(axes, mode=mode)
                      for axes in product("XYZ", repeat=3)}
            marginals = {}
            for axes, table in tables.items():
                self.assertEqual(sum(table.values()), 1)
                self.assertGreaterEqual(min(table.values()), 0)
                for dropped in range(3):
                    other_axes = axes[:dropped] + axes[dropped + 1:]
                    marginal = Counter()
                    for labels, probability in table.items():
                        other_labels = labels[:dropped] + labels[dropped + 1:]
                        marginal[other_labels] += probability
                    key = (dropped, other_axes)
                    self.assertEqual(marginals.setdefault(key, marginal), marginal)

    def test_projection_and_classical_controls_across_depths(self):
        for depth in range(1, 9):
            for parties in (2, 3, 5):
                state = SharedEndpoint(endpoint_profiles(depth, 3), parties)
                self.assertGreater(state.projection_probability(), 0)
                self.assertLessEqual(state.projection_probability(), 1)
                self.assertLessEqual(state.mermin(mode="retained"), mermin_local_bound(parties))
                self.assertEqual(state.mermin(mode="dephased"), 0)
                self.assertEqual(state.mermin(mode="independent"), 1)

    def test_adapted_chsh_and_depth_two_arity_formula(self):
        for depth in range(1, 9):
            state = SharedEndpoint(endpoint_profiles(depth, 3), 2)
            diagonal = {value for labels, value in state.amplitudes.items() if labels[0] == labels[1]}
            off_diagonal = {value for labels, value in state.amplitudes.items() if labels[0] != labels[1]}
            self.assertEqual(len(diagonal), 1)
            self.assertEqual(len(off_diagonal), 1)
            self.assertGreater(next(iter(diagonal)), next(iter(off_diagonal)))
            self.assertEqual(state.moment("XX"), 1)
            self.assertGreater(state.chsh_adapted_squared(), 4)
        profiles = endpoint_profiles(2, 3)
        for parties in range(2, 8):
            expected = 1 + Fraction(60 * (2**(parties - 1) - 1), 4**parties + 60)
            self.assertEqual(SharedEndpoint(profiles, parties).mermin(), expected)

    def test_adding_a_party_changes_the_preparation(self):
        profiles = endpoint_profiles(2, 3)
        bipartite, tripartite = (SharedEndpoint(profiles, n) for n in (2, 3))
        self.assertEqual(bipartite.moment("XX"), 1)
        self.assertEqual(tripartite.moment("XXI"), Fraction(22, 31))
        self.assertEqual(bipartite.moment("ZZ"), Fraction(15, 19))
        self.assertEqual(tripartite.moment("ZZI"), Fraction(15, 31))


if __name__ == "__main__":
    unittest.main()

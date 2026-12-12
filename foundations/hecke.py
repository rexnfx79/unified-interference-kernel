"""Exact GL(2) lattice correspondences and fixed shared-endpoint preparations."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod, sqrt
from typing import NamedTuple


class Lattice(NamedTuple):
    """Columns (t**a, 0), (r, t**b), with deg(r) < a.

    The base-q digits of r are coefficients, in increasing degree order.
    q is prime. Integer shifts below only move digits or append a digit.
    """

    a: int
    b: int
    r: int = 0

    def children(self, q):
        """Take the inverse images of the lines in this lattice modulo t."""
        yield Lattice(self.a, self.b + 1, q * self.r % q**self.a)
        for coefficient in range(q):
            yield Lattice(self.a + 1, self.b, self.r + coefficient * q**self.a)

    def shape(self, q):
        valuation = min(self.a, self.b)
        if self.r:
            value = self.r
            valuation = 0
            while valuation < min(self.a, self.b) and value % q == 0:
                value //= q
                valuation += 1
        return self.a + self.b - valuation, valuation


ROOT = Lattice(0, 0)
LABELS = range(4)


def advance(counts, depth, q):
    """Linearize successive index-q modifications, retaining multiplicities."""
    for _ in range(depth):
        next_counts = Counter()
        for lattice, count in counts.items():
            for child in lattice.children(q):
                next_counts[child] += count
        counts = next_counts
    return counts


def endpoint_profiles(depth, q):
    """For each endpoint, count paths separately for each first line."""
    if depth < 1:
        raise ValueError("A first line requires positive depth")
    counts = defaultdict(lambda: [0] * (q + 1))
    for first, child in enumerate(ROOT.children(q)):
        for endpoint, count in advance({child: 1}, depth - 1, q).items():
            counts[endpoint][first] = count
    return {endpoint: tuple(profile) for endpoint, profile in counts.items()}


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


class SharedEndpoint:
    """The branch at endpoint e is the tensor power of its first-line profile.

    Counting paths as amplitudes is the fixed linearization. Keeping the
    endpoint gives a mixture of product states. Uniform projection of the
    endpoint coherently adds those branches and is a conditional operation.
    Measurements are fixed on the original four lines over F3.
    """

    def __init__(self, profiles, parties):
        if parties < 2 or not profiles or any(len(p) != 4 for p in profiles.values()):
            raise ValueError("Use at least two parties and four first lines over F3")
        self.parties = parties
        self.profiles = Counter(profiles.values())
        self.labels = tuple(product(LABELS, repeat=parties))
        self.independent_profile = tuple(
            sum(profile[j] * count for profile, count in self.profiles.items())
            for j in LABELS
        )
        self.retained_norm = sum(
            count * dot(profile, profile)**parties
            for profile, count in self.profiles.items()
        )
        self.amplitudes = {
            labels: sum(count * prod(profile[j] for j in labels)
                        for profile, count in self.profiles.items())
            for labels in self.labels
        }
        self.coherent_norm = dot(self.amplitudes.values(), self.amplitudes.values())

    def projection_probability(self):
        return Fraction(
            self.coherent_norm, self.retained_norm * self.profiles.total()
        )

    def moment(self, axes, *, mode="coherent"):
        """Exact Pauli product expectation in the fixed logical qubit.

        First-line order is e1, e2, e2+e1, e2-e1. The projective map
        z -> -1/z flips the low bit, the same bit used by the sign phase.
        """
        if len(axes) != self.parties or set(axes) - set("IXYZ"):
            raise ValueError("Use a Pauli axis or I for each party")
        if mode not in {"coherent", "retained", "dephased", "independent"}:
            raise ValueError("Unknown preparation")
        flips = tuple(axis in "XY" for axis in axes)
        signs = tuple(axis in "YZ" for axis in axes)
        y_count = axes.count("Y")
        if y_count % 2:
            return Fraction(0)
        phase = (-1)**(y_count // 2)

        def sign(labels):
            return (-1)**sum(label & 1 for label, use_sign in zip(labels, signs) if use_sign)

        if mode in {"coherent", "dephased"}:
            if mode == "dephased" and any(flips):
                return Fraction(0)
            total = sum(
                amplitude * self.amplitudes[tuple(j ^ flip for j, flip in zip(labels, flips))]
                * sign(labels)
                for labels, amplitude in self.amplitudes.items()
            )
            return Fraction(phase * total, self.coherent_norm)

        profiles = self.profiles if mode == "retained" else {self.independent_profile: 1}
        numerator = 0
        denominator = 0
        for profile, count in profiles.items():
            factors = [
                sum(profile[j] * profile[j ^ flip] * (-1)**((j & 1) * use_sign)
                    for j in LABELS)
                for flip, use_sign in zip(flips, signs)
            ]
            numerator += count * prod(factors)
            denominator += count * dot(profile, profile)**self.parties
        return Fraction(phase * numerator, denominator)

    def probabilities(self, axes, *, mode="coherent"):
        """Born probabilities from the parity moments of all subsets."""
        if set(axes) - set("XYZ"):
            raise ValueError("Use a measured Pauli axis for each party")
        subsets = tuple(product((False, True), repeat=self.parties))
        moments = {
            subset: self.moment(
                "".join(axis if active else "I" for axis, active in zip(axes, subset)),
                mode=mode,
            )
            for subset in subsets
        }
        return {
            outcomes: sum(
                value * prod(outcome for outcome, active in zip(outcomes, subset) if active)
                for subset, value in moments.items()
            ) / 2**self.parties
            for outcomes in product((-1, 1), repeat=self.parties)
        }

    def chsh_coefficient(self, *, mode="coherent"):
        """CHSH / sqrt(2) for Z,X and (Z+X)/sqrt(2),(Z-X)/sqrt(2)."""
        if self.parties != 2:
            raise ValueError("CHSH uses two parties")
        return self.moment("ZZ", mode=mode) + self.moment("XX", mode=mode)

    def chsh_adapted_squared(self):
        """CHSH squared with Bob's axes proportional to <XX>X ± <ZZ>Z."""
        if self.parties != 2:
            raise ValueError("CHSH uses two parties")
        return 4 * (self.moment("XX")**2 + self.moment("ZZ")**2)

    def mermin(self, *, mode="coherent"):
        """Real part of <(X+iY)**tensor parties>, with fixed local axes."""
        return sum(
            (-1)**(count // 2) * comb(self.parties, count)
            * self.moment("Y" * count + "X" * (self.parties - count), mode=mode)
            for count in range(0, self.parties + 1, 2)
        )


def mermin_local_bound(parties):
    """Enumerate classical settings with deterministic outcomes."""
    terms = [
        (subset, (-1)**(size // 2))
        for size in range(0, parties + 1, 2)
        for subset in combinations(range(parties), size)
    ]
    return max(
        abs(sum(sign * prod(y if index in subset else x for index, (x, y) in enumerate(strategy))
                for subset, sign in terms))
        for strategy in product(tuple(product((-1, 1), repeat=2)), repeat=parties)
    )


def main():
    passes = {label: [] for label in ("CHSH", "CHSH adapted", "Mermin(3)", "Mermin(5)", "Mermin(7)")}
    print("depth endpoints      CHSH   Mermin(3)   Mermin(5)   Mermin(7)   projection(3)")
    for depth in range(1, 13):
        profiles = endpoint_profiles(depth, 3)
        tripartite = SharedEndpoint(profiles, 3)
        bipartite = SharedEndpoint(profiles, 2)
        coefficient = bipartite.chsh_coefficient()
        scores = (tripartite.mermin(), SharedEndpoint(profiles, 5).mermin(),
                  SharedEndpoint(profiles, 7).mermin())
        if coefficient**2 > 2:
            passes["CHSH"].append(depth)
        if bipartite.chsh_adapted_squared() > 4:
            passes["CHSH adapted"].append(depth)
        for parties, score, bound in zip((3, 5, 7), scores, (2, 4, 8)):
            if abs(score) > bound:
                passes[f"Mermin({parties})"].append(depth)
        print(
            f"{depth:5} {len(profiles):9} {float(coefficient) * sqrt(2):9.6f}"
            + "".join(f" {float(score):11.6f}" for score in scores)
            + f" {float(tripartite.projection_probability()):15.8g}"
        )
        if depth == 2:
            print(f"      depth 2 exact: Mermin(3)={scores[0]}, "
                  f"retained Mermin(3)={tripartite.mermin(mode='retained')}, "
                  f"projection={tripartite.projection_probability()}, CHSH/sqrt(2)={coefficient}")
    for label, depths in passes.items():
        print(f"{label} violations by exact comparison: {depths}")


if __name__ == "__main__":
    main()

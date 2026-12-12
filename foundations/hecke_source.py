"""Fixed three-leg source and endpoint projections, with exact pair diagnostics."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import sqrt

from foundations.hecke import SharedEndpoint, endpoint_profiles


class ShapeProjection:
    """Project uniformly within each Smith shape and keep the shape record."""

    def __init__(self, profiles):
        groups = defaultdict(dict)
        for endpoint, profile in profiles.items():
            groups[endpoint.shape(3)][endpoint] = profile
        states = {shape: SharedEndpoint(group, 3) for shape, group in groups.items()}
        retained_norm = sum(state.retained_norm for state in states.values())
        self.branches = {
            shape: (state, state.projection_probability() * state.retained_norm / retained_norm)
            for shape, state in states.items()
        }
        self.success = sum(weight for _, weight in self.branches.values())

    def moment(self, axes):
        return sum(weight * state.moment(axes)
                   for state, weight in self.branches.values()) / self.success

    def mermin(self):
        return sum(weight * state.mermin()
                   for state, weight in self.branches.values()) / self.success


def axis_pair(first, second, a, b):
    axes = ["I"] * 3
    axes[first], axes[second] = a, b
    return "".join(axes)


def pair_chsh(moment, first, second):
    """Return the fixed and optimized traceless-qubit CHSH values squared.

    The three-axis correlation matrix is diagonal for these preparations.
    For a diagonal correlation matrix, CHSH squared is four times the sum of
    the two largest squared entries, using orthogonal directions for Bob's
    sum and difference and aligning Alice with their images.
    """
    correlations = {
        (a, b): moment(axis_pair(first, second, a, b))
        for a, b in product("XYZ", repeat=2)
    }
    if any(value for (a, b), value in correlations.items() if a != b):
        raise ValueError("This diagnostic requires diagonal pair correlations")
    fixed = 2 * (correlations["X", "X"] + correlations["Z", "Z"])**2
    strongest = sorted(correlations[a, a]**2 for a in "XYZ")
    return fixed, 4 * sum(strongest[-2:])


def anticommutation_bound(moment):
    """Squares for XX on AC and ZZ on AB, which anticommute at A."""
    return moment("XIX")**2 + moment("ZZI")**2


def announce_third_x(moment, outcome):
    """Pair moments conditioned on the third party's announced X result."""
    if outcome not in (-1, 1):
        raise ValueError("An X outcome is +1 or -1")
    normalization = 1 + outcome * moment("IIX")
    if normalization <= 0:
        raise ValueError("Cannot condition on an impossible outcome")

    def conditioned(axes):
        if len(axes) != 3 or axes[2] != "I":
            raise ValueError("Measure only the first two parties after announcing X")
        return (moment(axes) + outcome * moment(axes[:2] + "X")) / normalization

    return normalization / 2, conditioned


def main():
    print("depth     preparation            success     Mermin   CHSH fixed / optimized")
    passes = defaultdict(list)
    for depth in range(1, 13):
        profiles = endpoint_profiles(depth, 3)
        source = SharedEndpoint(profiles, 3)
        projected = ShapeProjection(profiles)
        primitive, primitive_weight = projected.branches[depth, 0]

        def retained(axes):
            return source.moment(axes, mode="retained")

        modes = (
            ("global", source.projection_probability(), source.moment, source.mermin()),
            ("shape", projected.success, projected.moment, projected.mermin()),
            ("primitive", primitive_weight, primitive.moment, primitive.mermin()),
            ("retained", Fraction(1), retained, source.mermin(mode="retained")),
        )
        for name, probability, moment, score in modes:
            pairs = {pair_chsh(moment, first, second)
                     for first, second in combinations(range(3), 2)}
            if len(pairs) != 1:
                raise AssertionError("Pair experiments should agree by leg symmetry")
            fixed, optimized = pairs.pop()
            if abs(score) > 2:
                passes[name, "Mermin"].append(depth)
            if optimized > 4:
                passes[name, "CHSH"].append(depth)
            print(f"{depth:5}     {name:12} {float(probability):13.7g} {float(score):10.6f}"
                  f"    {sqrt(fixed):9.6f} / {sqrt(optimized):.6f}")
            if depth == 2:
                print(f"          exact: success={probability}, Mermin={score}, "
                      f"pair CHSH squared={fixed}/{optimized}")
        for outcome in (-1, 1):
            _, assisted = announce_third_x(primitive.moment, outcome)
            if pair_chsh(assisted, 0, 1)[1] != 8:
                raise AssertionError("A primitive branch should localize a Bell pair")
    for name, *_ in modes:
        print(f"{name}: Mermin violations={passes[name, 'Mermin']}; "
              f"optimized pair CHSH violations={passes[name, 'CHSH']}")


if __name__ == "__main__":
    main()

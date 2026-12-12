"""Exact forgetting and arithmetic return tests for finite Hecke flags."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from typing import NamedTuple

from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import (
    RESIDUE_ORDER, two_step_matches,
)
from foundations.hecke import ROOT, Lattice, advance, dot, endpoint_profiles


def flag_fibers(depth, q):
    flags = [(ROOT,)]
    for _ in range(depth):
        flags = [flag + (child,) for flag in flags for child in flag[-1].children(q)]
    fibers = defaultdict(list)
    for flag in flags:
        fibers[flag[-1]].append(flag)
    return fibers


def forget(source_masses, project):
    """Return transported masses and the squared entries of normalized forgetting."""
    targets = {flag: project(flag) for flag in source_masses}
    masses = Counter()
    for flag, target in targets.items():
        masses[target] += source_masses[flag]
    entries = {
        flag: (target, Fraction(source_masses[flag], masses[target]))
        for flag, target in targets.items()
    }
    return masses, entries


def compose_forgetting(first, second):
    # There is exactly one intermediate record for each input column.
    return {
        flag: (second[midpoint][0], probability * second[midpoint][1])
        for flag, (midpoint, probability) in first.items()
    }


def classical_round_trip(populations, entries):
    """Forget a record and resample according to the same refinement weights."""
    coarse = Counter()
    for flag, (target, _) in entries.items():
        coarse[target] += populations[flag]
    return {flag: coarse[target] * probability for flag, (target, probability) in entries.items()}


def local_fibers(flags, index):
    _, entries = forget(dict.fromkeys(flags, 1), lambda flag: flag[:index] + flag[index + 1:])
    groups = defaultdict(list)
    for flag, (coarse, _) in entries.items():
        groups[coarse].append(flag)
    return groups.values()


def local_components(flags):
    """Connect flags that differ only in one intermediate lattice."""
    parents = {flag: flag for flag in flags}

    def find(flag):
        while flag != parents[flag]:
            flag = parents[flag]
        return flag

    for index in range(1, len(flags[0]) - 1):
        for group in local_fibers(flags, index):
            representative = find(group[0])
            for flag in group[1:]:
                parents[find(flag)] = representative
    return Counter(find(flag) for flag in flags)


def midpoint_comparison(flags):
    source = dict.fromkeys(flags, 1)

    def endpoints(flag):
        return flag[0], flag[-1]

    _, direct = forget(source, endpoints)
    midpoint, first = forget(source, lambda flag: (flag[0], flag[2], flag[-1]))
    _, weighted_second = forget(midpoint, endpoints)
    _, unit_second = forget(dict.fromkeys(midpoint, 1), endpoints)
    return direct, compose_forgetting(first, weighted_second), compose_forgetting(first, unit_second)


def parent_return(depth, q):
    """The parent-child incidence times its transpose on endpoint lattices."""
    kernel = defaultdict(Counter)
    for parent in advance({ROOT: 1}, depth - 1, q):
        children = tuple(parent.children(q))
        for left, right in product(children, repeat=2):
            kernel[left][right] += 1
    return kernel


def square_kernel(kernel):
    squared = defaultdict(Counter)
    for left, row in kernel.items():
        for midpoint, first in row.items():
            for right, second in kernel[midpoint].items():
                squared[left][right] += first * second
    return squared


class Moments(NamedTuple):
    mean: Fraction
    variance: Fraction


def expectation_numerators(left_profiles, right_profiles, matches, left_op, right_op):
    coherent = dephased = 0
    left_norms = {e: dot(profile, profile) for e, profile in left_profiles.items()}
    right_norms = {f: dot(profile, profile) for f, profile in right_profiles.items()}
    for e, f in matches:
        dephased += left_op[e][e] * right_op[f][f] * left_norms[e] * right_norms[f]
        for other_e, factor_e in left_op[e].items():
            overlap_e = dot(left_profiles[e], left_profiles[other_e])
            if overlap_e:
                for other_f, factor_f in right_op[f].items():
                    if (other_e, other_f) in matches:
                        overlap_f = dot(right_profiles[f], right_profiles[other_f])
                        coherent += factor_e * factor_f * overlap_e * overlap_f
    return coherent, dephased


def return_moments(left_profiles, right_profiles, matches, left_op, right_op):
    """Evaluate the same endpoint/relative state with and without endpoint phases."""
    mass = sum(dot(left_profiles[e], left_profiles[e]) * dot(right_profiles[f], right_profiles[f])
               for e, f in matches)
    means = expectation_numerators(left_profiles, right_profiles, matches, left_op, right_op)
    second = expectation_numerators(left_profiles, right_profiles, matches,
                                    square_kernel(left_op), square_kernel(right_op))
    return tuple(
        Moments(Fraction(mean, mass), Fraction(square, mass) - Fraction(mean, mass)**2)
        for mean, square in zip(means, second)
    )


def main():
    q = RESIDUE_ORDER
    two = flag_fibers(2, q)
    four = flag_fibers(4, q)
    print("shape   histories  lossless dimension  dephased pass on joint support")
    for e, flags in (
        (Lattice(1, 1), two[Lattice(1, 1)]),
        (Lattice(2, 2), four[Lattice(2, 2)]),
        (Lattice(3, 1), four[Lattice(3, 1)]),
        (Lattice(4, 0), four[Lattice(4, 0)]),
    ):
        rank = len(local_components(flags))
        print(f"{str(e.shape(q)):8} {len(flags):8} {rank:19} {Fraction(rank, len(flags))!s:>30}")
        if len(flags[0]) == 5:
            direct, weighted, naive = midpoint_comparison(flags)
            if direct != weighted:
                raise AssertionError("Inherited counts failed composition")
            uniform = dict.fromkeys(flags, Fraction(1, len(flags)))
            if classical_round_trip(uniform, weighted) != uniform:
                raise AssertionError("Classical counting refinement failed round trip")
            counts = Counter(probability for _, probability in naive.values())
            print(f"         unit-midpoint squared coefficients and multiplicities: {sorted(counts.items())}")

    print("case             operator        coherent mean  dephased mean     coherent variance  dephased variance")
    for depth in (2, 3):
        left = endpoint_profiles(depth, q)
        right = endpoint_profiles(depth + 2, q)
        left_op = parent_return(depth, q)
        equal = {(end, end) for end in left}
        for name, profiles, relation, both in (
            (f"equal {depth}", left, equal, left_op),
            (f"scalar {depth}->{depth+2}", right, set(two_step_matches(left, scalar=True)), parent_return(depth + 2, q)),
            (f"cyclic {depth}->{depth+2}", right, set(two_step_matches(left, scalar=False)), parent_return(depth + 2, q)),
        ):
            for tag, right_op in (("left", {endpoint: {endpoint: 1} for endpoint in profiles}),
                                  ("both", both)):
                coherent, dephased = return_moments(left, profiles, relation, left_op, right_op)
                print(f"{name:17} {tag:5} {str(coherent.mean):>18} {str(dephased.mean):>14}"
                      f" {str(coherent.variance):>23} {str(dephased.variance):>18}")


if __name__ == "__main__":
    main()

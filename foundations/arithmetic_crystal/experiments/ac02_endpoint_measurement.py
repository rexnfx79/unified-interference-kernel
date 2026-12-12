"""Complete Fourier measurement of a Hecke endpoint register."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import sqrt
from typing import NamedTuple

from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import (
    RESIDUE_ORDER, chsh_coefficient, two_step_matches, weighted_amplitude_matrix,
)
from foundations.hecke import LABELS, dot, endpoint_profiles


class EndpointClass(NamedTuple):
    shape: tuple[int, int]
    direction: int | None


def endpoint_class(lattice):
    """Reduce the primitive representative modulo t to recover its first line."""
    q = RESIDUE_ORDER
    shape = lattice.shape(q)
    long, short = shape
    if long == short:
        return EndpointClass(shape, None)
    # Use the first column if it survives after removing the common power
    # of t. Otherwise the second column determines the line.
    if lattice.a == short or lattice.b != short:
        return EndpointClass(shape, 0)
    residue = lattice.r // q**short % q
    return EndpointClass(shape, residue + 1)


def endpoint_classes(profiles):
    classes = {end: endpoint_class(end) for end in profiles}
    vectors = {}
    for end, key in classes.items():
        vector = profiles[end]
        if vectors.setdefault(key, vector) != vector:
            raise ValueError("Profiles differ within one endpoint class")
    return classes, vectors


def classify_matches(left_profiles, right_profiles, matches):
    left_classes, left_vectors = endpoint_classes(left_profiles)
    right_classes, right_vectors = endpoint_classes(right_profiles)
    counts = Counter((left_classes[left], right_classes[right]) for left, right in matches)
    return counts, left_vectors, right_vectors


def independent_with_same_shapes(counts):
    """Mix independent endpoint choices at the original probabilities of shape pairs."""
    totals = Counter()
    left_classes = defaultdict(set)
    right_classes = defaultdict(set)
    for (left, right), count in counts.items():
        totals[left.shape, right.shape] += count
        left_classes[left.shape].add(left)
        right_classes[right.shape].add(right)

    independent = {}
    for (left_shape, right_shape), count in totals.items():
        left = left_classes[left_shape]
        right = right_classes[right_shape]
        for pair in product(left, right):
            independent[pair] = Fraction(count, len(left) * len(right))
    return independent


def character(mode, direction):
    return (-1)**((mode & direction).bit_count())


def matrix_norm(matrix):
    return sum(dot(row, row) for row in matrix)


class Outcome(NamedTuple):
    shapes: tuple[tuple[int, int], tuple[int, int]]
    difference: int
    mode: int
    weight: Fraction
    matrix: tuple[tuple[int, ...], ...]

    def corrected_matrix(self, *, align):
        shift = self.difference if align else 0
        return tuple(tuple(character(self.mode, u) * self.matrix[u][v ^ shift] for v in LABELS)
                     for u in LABELS)


def measure_endpoint(counts, left_vectors, right_vectors):
    """Build all the populated outcomes, with weight before global normalization."""
    blocks = defaultdict(dict)
    for (left, right), count in counts.items():
        anchor = left.direction if left.direction is not None else right.direction
        difference = left.direction ^ right.direction if None not in (left.direction, right.direction) else 0
        block = blocks[(left.shape, right.shape), difference]
        if anchor in block:
            raise ValueError("The shape pair and directions must identify one profile pair")
        block[anchor] = count, left_vectors[left], right_vectors[right]

    outcomes = []
    for (shapes, difference), block in blocks.items():
        counts_in_block = {count for count, _, _ in block.values()}
        if len(counts_in_block) != 1 or set(block) not in ({None}, set(LABELS)):
            raise ValueError("Expected equal multiplicities in a complete translation orbit")
        copies = next(iter(counts_in_block))
        modes = (0,) if None in block else LABELS
        for mode in modes:
            weights = Counter()
            for direction, (_, left, right) in block.items():
                weights[left, right] += character(mode, direction or 0)
            matrix = weighted_amplitude_matrix(weights)
            weight = Fraction(copies, len(block)) * matrix_norm(matrix)
            if weight:
                outcomes.append(Outcome(shapes, difference, mode, weight, matrix))
    return outcomes


def branch_mass(counts, left_vectors, right_vectors):
    return sum(count * dot(left_vectors[left], left_vectors[left])
               * dot(right_vectors[right], right_vectors[right])
               for (left, right), count in counts.items())


def uniform_success(counts, left_vectors, right_vectors):
    weights = Counter()
    for (left, right), count in counts.items():
        weights[left_vectors[left], right_vectors[right]] += count
    mass = branch_mass(counts, left_vectors, right_vectors)
    return Fraction(matrix_norm(weighted_amplitude_matrix(weights)), sum(counts.values()) * mass)


def corrected_mixture(outcomes, *, align):
    """Combine equal conditional amplitude matrices for the ensemble comparison."""
    weights = Counter()
    total = sum(outcome.weight for outcome in outcomes)
    for outcome in outcomes:
        weights[outcome.corrected_matrix(align=align)] += outcome.weight / total
    return weights


def all_outcome_score(outcomes):
    total = sum(outcome.weight for outcome in outcomes)
    raw = sum(outcome.weight * chsh_coefficient(outcome.matrix) for outcome in outcomes) / total
    phase = sum(weight * chsh_coefficient(matrix)
                for matrix, weight in corrected_mixture(outcomes, align=False).items())
    aligned = sum(weight * chsh_coefficient(matrix)
                  for matrix, weight in corrected_mixture(outcomes, align=True).items())
    return raw, phase, aligned


def aligned_prediction(counts, left_vectors, right_vectors):
    """Average ZZ from the squared profile contrast, plus XX=1 by the correction."""
    def contrast(vector):
        return max(vector)**2 - min(vector)**2

    numerator = sum(count * contrast(left_vectors[left]) * contrast(right_vectors[right])
                    for (left, right), count in counts.items())
    return 1 + Fraction(numerator, branch_mass(counts, left_vectors, right_vectors))


def report(label, counts, left, right):
    outcomes = measure_endpoint(counts, left, right)
    if sum(outcome.weight for outcome in outcomes) != branch_mass(counts, left, right):
        raise AssertionError(f"Endpoint measurement lost probability for {label}")
    raw, phase, aligned = all_outcome_score(outcomes)
    control = measure_endpoint(independent_with_same_shapes(counts), left, right)
    if corrected_mixture(outcomes, align=True) != corrected_mixture(control, align=True):
        raise AssertionError(f"Independent endpoint control differs for {label}")
    if all_outcome_score(control)[1] != 1:
        raise AssertionError(f"Independent endpoint directions did not cancel for {label}")
    if aligned != aligned_prediction(counts, left, right):
        raise AssertionError(f"Profile-contrast prediction failed for {label}")
    print(
        f"{label:14} {float(uniform_success(counts, left, right)):13.7g}"
        f" {float(raw)*sqrt(2):10.6f} {float(phase)*sqrt(2):10.6f} {float(aligned)*sqrt(2):10.6f}"
        f"  {str(aligned):>15} sqrt(2)"
    )


def main():
    print("case           uniform accept        raw      phase    aligned  exact aligned")
    for depth in range(1, 9):
        profiles = endpoint_profiles(depth, RESIDUE_ORDER)
        report(f"equal {depth}", *classify_matches(profiles, profiles, ((end, end) for end in profiles)))
    for depth in (2, 3):
        left = endpoint_profiles(depth, RESIDUE_ORDER)
        right = endpoint_profiles(depth + 2, RESIDUE_ORDER)
        for name, scalar in (("scalar", True), ("cyclic", False)):
            report(f"{name} {depth}->{depth+2}",
                   *classify_matches(left, right, two_step_matches(left, scalar=scalar)))
    print("The aligned ensemble matched independent endpoints with the same shape-pair distribution in every case.")


if __name__ == "__main__":
    main()

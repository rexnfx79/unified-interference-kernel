"""Measure each Hecke endpoint locally, keeping the full announced transcript."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import sqrt
from typing import NamedTuple

from foundations.arithmetic_crystal.experiments.ac02_endpoint_measurement import (
    EndpointClass, branch_mass, character, endpoint_classes, matrix_norm,
)
from foundations.arithmetic_crystal.experiments.ac02_hecke_relative import (
    RESIDUE_ORDER, Z_ON_LABEL, relative_moments, two_step_matches, weighted_amplitude_matrix,
)
from foundations.hecke import LABELS, dot, endpoint_profiles


# Constant projective involutions taking each of the four leading lines to e1.
TO_FIRST_LINE = (
    ((1, 0), (0, 1)),
    ((0, -1), (1, 0)),
    ((1, 1), (1, -1)),
    ((-1, 1), (1, 1)),
)
CALIBRATED_SLOPE = Fraction(3, 7)


def orbit_key(lattice, endpoint):
    """Move to the first direction, then record the primitive projective line."""
    long, short = endpoint.shape
    if endpoint.direction is None:
        return endpoint.shape, ()
    q = RESIDUE_ORDER
    # A primitive column generates the reduced lattice modulo t**(long-short).
    x, y = (1, 0) if lattice.a == short else (lattice.r // q**short, q**(lattice.b - short))
    (a, b), (c, d) = TO_FIRST_LINE[endpoint.direction]
    first, second = [], []
    for _ in range(long - short):
        x, dx = divmod(x, q)
        y, dy = divmod(y, q)
        first.append((a * dx + b * dy) % q)
        second.append((c * dx + d * dy) % q)
    inverse = pow(first[0], -1, q)
    ratio = []
    # Recover second/first coefficient by coefficient in the truncated ring.
    for i, coefficient in enumerate(second):
        used = sum(first[j] * ratio[i - j] for j in range(1, i + 1))
        ratio.append((coefficient - used) * inverse % q)
    return endpoint.shape, tuple(ratio)


class OrbitPair(NamedTuple):
    left_shape: tuple[int, int]
    right_shape: tuple[int, int]
    directions: frozenset[tuple[int | None, int | None]]


def local_blocks(left_profiles, right_profiles, matches):
    left_classes, left_vectors = endpoint_classes(left_profiles)
    right_classes, right_vectors = endpoint_classes(right_profiles)
    left_orbits = {e: orbit_key(e, key) for e, key in left_classes.items()}
    right_orbits = {f: orbit_key(f, key) for f, key in right_classes.items()}
    edges = defaultdict(set)
    for e, f in matches:
        edges[left_orbits[e], right_orbits[f]].add((left_classes[e].direction, right_classes[f].direction))
    blocks = Counter(
        OrbitPair(left[0], right[0], frozenset(directions))
        for (left, right), directions in edges.items()
    )
    return blocks, left_vectors, right_vectors


def class_counts(blocks):
    """Forget local orbit indices and retain the shape and direction incidence counts."""
    counts = Counter()
    for block, multiplicity in blocks.items():
        for u, v in block.directions:
            counts[EndpointClass(block.left_shape, u), EndpointClass(block.right_shape, v)] += multiplicity
    return counts


def independent_blocks(blocks):
    """Replace the edges by independent choices within each shape pair."""
    totals = Counter()
    for block, multiplicity in blocks.items():
        totals[block.left_shape, block.right_shape] += len(block.directions) * multiplicity
    independent = {}
    for (left, right), count in totals.items():
        directions = frozenset(product(
            (None,) if left[0] == left[1] else LABELS,
            (None,) if right[0] == right[1] else LABELS,
        ))
        independent[OrbitPair(left, right, directions)] = Fraction(count, len(directions))
    return independent


def profile_bias(vector):
    return sum(sign * value**2 for sign, value in zip(Z_ON_LABEL, vector))


class Scores(NamedTuple):
    phase: Fraction
    geometry: Fraction
    optimal: Fraction
    dephased_xx: Fraction
    dephased_zz: Fraction

    @property
    def dephased(self):
        return self.dephased_xx + self.dephased_zz


def score_local_readout(blocks, left_vectors, right_vectors):
    """Scores in units of sqrt(2), with every local outcome included."""
    total = branch_mass(class_counts(blocks), left_vectors, right_vectors)
    phase_sum = geometry_sum = optimal_sum = Fraction(0)
    dephased_xx = dephased_zz = Fraction(0)
    for block, repeat in blocks.items():
        profiles = {
            (u, v): (left_vectors[EndpointClass(block.left_shape, u)],
                     right_vectors[EndpointClass(block.right_shape, v)])
            for u, v in block.directions
        }
        left_modes = (0,) if block.left_shape[0] == block.left_shape[1] else LABELS
        right_modes = (0,) if block.right_shape[0] == block.right_shape[1] else LABELS
        mode_count = len(left_modes) * len(right_modes)
        mass = sum(dot(left, left) * dot(right, right) for left, right in profiles.values())
        classical_zz = sum(profile_bias(left) * profile_bias(right) for left, right in profiles.values())
        geometry_sign = -1 if classical_zz < 0 else 1
        seen_mass = 0
        sign_sum = 0
        conditional_phase = conditional_optimal = Fraction(0)
        for a, b in product(left_modes, right_modes):
            signs = Counter()
            for (u, v), pair in profiles.items():
                signs[pair] += character(a, u or 0) * character(b, v or 0)
            matrix = weighted_amplitude_matrix(signs)
            norm = matrix_norm(matrix)
            zz = Fraction(0)
            if norm:
                moments = relative_moments(matrix)
                if moments["XX"] != character(a ^ b, 1):
                    raise ValueError("The endpoint relation breaks the common translation symmetry")
                zz = moments["ZZ"]
            optimal_sign = geometry_sign if zz == 0 else (-1 if zz < 0 else 1)
            seen_mass += norm
            sign_sum += optimal_sign
            conditional_phase += norm * zz
            conditional_optimal += norm * abs(zz)
        if seen_mass != mode_count * mass or conditional_phase != mode_count * classical_zz:
            raise AssertionError("Local Fourier probabilities or diagonal moments failed completeness")
        phase_sum += repeat * (mass + classical_zz)
        geometry_sum += repeat * (mass + abs(classical_zz))
        optimal_sum += repeat * (mass + conditional_optimal / mode_count)
        # In the dephased source the Fourier outcomes are uniform within
        # the block, and the character correction averages XX to zero
        # whenever at least one endpoint is noncentral.
        dephased_zz += repeat * Fraction(sign_sum * classical_zz, mode_count)
        if mode_count == 1:
            dephased_xx += repeat * mass
    return Scores(phase_sum / total, geometry_sum / total, optimal_sum / total,
                  dephased_xx / total, dephased_zz / total)


def rotated_chsh_squared(xx, zz, slope):
    """Bob's axes are (X ± slope Z)/sqrt(1+slope**2)."""
    return 4 * (xx + slope * zz)**2 / (1 + slope**2)


def coherence_threshold(scores, slope):
    """Visibility for S=2 along a fixed coherent-to-dephased mixture."""
    coherent = 1 + slope * (scores.optimal - 1)
    dephased = scores.dephased_xx + slope * scores.dephased_zz
    if rotated_chsh_squared(1, scores.optimal - 1, slope) <= 4:
        return None
    return (sqrt(1 + slope**2) - dephased) / (coherent - dephased)


def report(label, blocks, left, right):
    scores = score_local_readout(blocks, left, right)
    independent = score_local_readout(independent_blocks(blocks), left, right)
    if independent.optimal != 1:
        raise AssertionError("Independent endpoint control did not remain at sqrt(2)")
    if scores.dephased**2 > 2 or not scores.phase <= scores.geometry <= scores.optimal:
        raise AssertionError("Control or correction bound failed")
    z = scores.optimal - 1
    calibrated = rotated_chsh_squared(1, z, CALIBRATED_SLOPE)
    optimum = rotated_chsh_squared(1, z, z)
    threshold = coherence_threshold(scores, CALIBRATED_SLOPE)
    noise = f"{threshold:12.7f}" if threshold is not None else f"{'—':>12}"
    fixed = (scores.phase, scores.geometry, scores.optimal)
    print(f"{label:14}" + "".join(f" {float(score)*sqrt(2):10.6f}" for score in fixed)
          + f" {sqrt(calibrated):10.6f} {sqrt(optimum):10.6f}{noise}")


def main():
    print("case                phase   geometry best signs   slope 3/7 best slope  eta at 3/7")
    for depth in range(1, 9):
        profiles = endpoint_profiles(depth, RESIDUE_ORDER)
        report(f"equal {depth}", *local_blocks(profiles, profiles, ((e, e) for e in profiles)))
    for depth in (2, 3):
        left = endpoint_profiles(depth, RESIDUE_ORDER)
        right = endpoint_profiles(depth + 2, RESIDUE_ORDER)
        for name, scalar in (("scalar", True), ("cyclic", False)):
            report(f"{name} {depth}->{depth+2}", *local_blocks(left, right, two_step_matches(left, scalar=scalar)))


if __name__ == "__main__":
    main()

"""Select relative-state amplitudes by matching Hecke endpoints."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
from math import factorial, prod, sqrt
from random import Random

from foundations.arithmetic_crystal.experiments.ac02_adelic_phases import RELATIVE_SHIFT, RELATIVE_SIGN
from foundations.hecke import LABELS, Lattice, advance, endpoint_profiles


RESIDUE_ORDER = 3
RELATIVE_LABELS = ((0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1))
X_ON_LABEL = tuple(RELATIVE_LABELS.index(tuple(a ^ b for a, b in zip(label, RELATIVE_SHIFT)))
                   for label in RELATIVE_LABELS)
Z_ON_LABEL = tuple((-1)**sum(a * b for a, b in zip(label, RELATIVE_SIGN))
                   for label in RELATIVE_LABELS)


def match_blocks(left_profiles, right_profiles, matches):
    """Keep the branch profiles of a correspondence, grouped by shape on both sides."""
    blocks = defaultdict(lambda: ([], []))
    for left, right in matches:
        shapes = left.shape(RESIDUE_ORDER), right.shape(RESIDUE_ORDER)
        left_block, right_block = blocks[shapes]
        left_block.append(left_profiles[left])
        right_block.append(right_profiles[right])
    return tuple(blocks[key] for key in sorted(blocks))


def amplitude_matrix(profile_pairs):
    """Each matched branch has the outer product of the two path-count profiles."""
    return weighted_amplitude_matrix(Counter(profile_pairs))


def weighted_amplitude_matrix(multiplicities):
    """Sum profile outer products with specified multiplicities or character signs."""
    return tuple(
        tuple(sum(count * left[u] * right[v] for (left, right), count in multiplicities.items())
              for v in LABELS)
        for u in LABELS
    )


def matched_matrix(blocks):
    return amplitude_matrix(pair for left, right in blocks for pair in zip(left, right))


def shape_only_matrix(blocks):
    # Keep the shape pair, allow each left branch to match every right branch
    # in that block. Summing profiles implements the Cartesian product.
    return amplitude_matrix(
        (tuple(map(sum, zip(*left))), tuple(map(sum, zip(*right))))
        for left, right in blocks
    )


def relative_moments(matrix):
    """Evaluate the same relative X,Z masks on both sides of the invariant sector."""
    norm = sum(entry**2 for row in matrix for entry in row)
    if norm == 0:
        raise ValueError("The correspondence prepares a zero vector")
    moments = {}
    for a, b in product("XZ", repeat=2):
        numerator = 0
        for u, v in product(LABELS, repeat=2):
            target_u = X_ON_LABEL[u] if a == "X" else u
            target_v = X_ON_LABEL[v] if b == "X" else v
            sign_u = Z_ON_LABEL[u] if a == "Z" else 1
            sign_v = Z_ON_LABEL[v] if b == "Z" else 1
            numerator += matrix[u][v] * matrix[target_u][target_v] * sign_u * sign_v
        moments[a + b] = Fraction(numerator, norm)
    return moments


def chsh_coefficient(matrix):
    # Alice X,Z and Bob (X+Z)/sqrt(2),(X-Z)/sqrt(2).
    moments = relative_moments(matrix)
    return moments["XX"] + moments["ZZ"]


def chsh_squared(matrix):
    return 2 * chsh_coefficient(matrix)**2


def shuffled_matrices(blocks, samples=512, seed=20261210):
    """Permute right-hand incidences within each shape-pair block."""
    if len(blocks) == 1 and len(blocks[0][0]) == 4:
        left, right = blocks[0]
        for ordering in permutations(right):
            yield amplitude_matrix(zip(left, ordering))
        return

    random = Random(seed)
    for _ in range(samples):
        pairs = []
        for left, right in blocks:
            ordering = right.copy()
            random.shuffle(ordering)
            pairs.extend(zip(left, ordering))
        yield amplitude_matrix(pairs)


def depth_two_shuffle_distribution():
    """Exact shuffle distribution from the four groups of three primitive endpoints."""
    rows = tuple(row for row in product(range(4), repeat=4) if sum(row) == 3)
    choices = Counter()
    for first_three in product(rows, repeat=3):
        last = tuple(3 - sum(column) for column in zip(*first_three))
        if min(last) < 0:
            continue
        counts = (*first_three, last)
        # Number of labeled permutations with this contingency table.
        multiplicity = factorial(3)**8 // prod(factorial(entry) for row in counts for entry in row)
        # The scalar depth-two endpoint contributes 1 to every amplitude.
        matrix = tuple(tuple(1 + entry for entry in row) for row in counts)
        choices[chsh_squared(matrix)] += multiplicity
    return choices


def scalar_dilation(lattice):
    """Multiplication by t; increase the colength by two."""
    return Lattice(lattice.a + 1, lattice.b + 1, RESIDUE_ORDER * lattice.r)


def two_step_matches(left_profiles, *, scalar):
    for start in sorted(left_profiles):
        middle_return = scalar_dilation(start)
        if scalar:
            yield start, middle_return
        else:
            for end in sorted(advance({start: 1}, 2, RESIDUE_ORDER)):
                if end != middle_return:
                    yield start, end


def tree_entries(steps):
    """Independent counts of walks between vertices at distances zero and two."""
    counts = {0: 1}
    for length in range(1, steps + 1):
        counts = {
            0: (RESIDUE_ORDER + 1) * counts.get(1, 0),
            **{distance: counts.get(distance - 1, 0) + RESIDUE_ORDER * counts.get(distance + 1, 0)
               for distance in range(1, length + 1)},
        }
    return counts[0], counts.get(2, 0)


def symmetric_matrix(diagonal, off_diagonal):
    return tuple(tuple(diagonal if u == v else off_diagonal for v in LABELS) for u in LABELS)


def two_step_prediction(depth, *, scalar):
    scalar_entries = tree_entries(2 * depth)
    if scalar:
        return symmetric_matrix(*scalar_entries)
    all_entries = tree_entries(2 * depth + 2)
    cyclic_entries = (total - (RESIDUE_ORDER + 1) * central
                      for total, central in zip(all_entries, scalar_entries))
    return symmetric_matrix(*cyclic_entries)


def report(label, blocks, prediction):
    matched = matched_matrix(blocks)
    if matched != prediction:
        raise AssertionError(f"Independent tree prediction failed for {label}")
    exact_score = chsh_squared(matched)
    coarse_score = chsh_squared(shape_only_matrix(blocks))
    if coarse_score != 2:
        raise AssertionError(f"Shape-only product control failed for {label}")
    controls = [chsh_squared(matrix) for matrix in shuffled_matrices(blocks)]
    if any(score > 8 for score in [exact_score, coarse_score, *controls]):
        raise AssertionError(f"Quantum bound failed for {label}")
    print(
        f"{label:14} {str((matched[0][0], matched[0][1])):18}"
        f" {sqrt(exact_score):9.6f} {sqrt(coarse_score):9.6f} {sqrt(max(controls)):11.6f}"
        f"  {sum(score > 4 for score in controls):3}/{len(controls):3}"
        f"  {sum(score >= exact_score for score in controls):3}/{len(controls):3}"
    )


def main():
    print("case           (diagonal, off)       |CHSH|     shape shuffle max   >2      >= match")
    for depth in range(1, 9):
        profiles = endpoint_profiles(depth, RESIDUE_ORDER)
        blocks = match_blocks(profiles, profiles, ((end, end) for end in sorted(profiles)))
        report(f"equal {depth}", blocks, symmetric_matrix(*tree_entries(2 * depth - 2)))

    for depth in (2, 3):
        left = endpoint_profiles(depth, RESIDUE_ORDER)
        right = endpoint_profiles(depth + 2, RESIDUE_ORDER)
        for name, scalar in (("scalar", True), ("cyclic", False)):
            prediction = two_step_prediction(depth, scalar=scalar)
            blocks = match_blocks(left, right, two_step_matches(left, scalar=scalar))
            report(f"{name} {depth}->{depth+2}", blocks, prediction)

    distribution = depth_two_shuffle_distribution()
    observed = chsh_squared(symmetric_matrix(*tree_entries(2)))
    print("Equal 2, exact shuffle probability")
    print("  violating CHSH:", Fraction(sum(n for score, n in distribution.items() if score > 4),
                                       distribution.total()))
    print("  meeting or exceeding the matched score:",
          Fraction(sum(n for score, n in distribution.items() if score >= observed), distribution.total()))


if __name__ == "__main__":
    main()

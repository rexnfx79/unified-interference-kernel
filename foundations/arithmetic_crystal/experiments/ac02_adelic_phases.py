"""Exact character and Weyl tests on a finite quotient of the rational diagonal."""

from fractions import Fraction
from itertools import product
from math import sqrt
from typing import NamedTuple


RELATIVE_SHIFT = (1, 1, 0)
RELATIVE_SIGN = (1, 0, 1)


def prime_power_factors(n):
    if n < 1:
        raise ValueError("Use a positive denominator")
    factors = {}
    p = 2
    while p * p <= n:
        power = 1
        while n % p == 0:
            n //= p
            power *= p
        if power > 1:
            factors[p] = power
        p += 1
    if n > 1:
        factors[n] = n
    return factors


def local_turns(r):
    """Phases in turns, using the negative real and positive finite convention."""
    r = Fraction(r)
    turns = {"inf": -r}
    for p, size in prime_power_factors(r.denominator).items():
        cofactor = r.denominator // size
        residue = r.numerator * pow(cofactor, -1, size) % size
        turns[p] = Fraction(residue, size)
    return turns


class Place(NamedTuple):
    size: int
    shift_unit: int
    phase_weight: int

    def translate(self, label, numerator):
        return (label + self.shift_unit * numerator) % self.size

    def phase(self, label, frequency, modulus):
        """Exponent of the common root of unity of order modulus."""
        return self.phase_weight * frequency * label % modulus


def places(modulus):
    """Local bases for a=k/N and b an integer, with N=modulus."""
    result = {"inf": Place(modulus, 1, -1)}
    for p, size in prime_power_factors(modulus).items():
        cofactor = modulus // size
        result[p] = Place(size, pow(cofactor, -1, size), cofactor)
    return result


def commutator_exponent(modulus, numerator=1, frequency=1, *, omit=()):
    """Combined phase for M(b)T(a) relative to T(a)M(b), in units of 1/N."""
    return sum(place.phase(place.translate(0, numerator), frequency, modulus)
               for name, place in places(modulus).items() if name not in omit) % modulus


def finite_label(modulus, local_labels):
    """CRT coordinate for the finite-place product, dual to the real label."""
    return sum(place.phase_weight * local_labels[p]
               for p, place in places(modulus).items() if p != "inf") % modulus


def joint_eigenvector(modulus, translation_mode, difference):
    """Sparse joint state as {basis label: phase exponent}; norm squared N."""
    return {
        (real, (real + difference) % modulus): -translation_mode * real % modulus
        for real in range(modulus)
    }


def qubit_correlations(modulus, shifts, signs, *, labels=None, dephased=False):
    """Pair moments for the uniform EPR states in paired coordinates.

    Each laboratory uses shifts of order two and a diagonal parity character.
    The state is uniform on |x,x> over the given labels, or its diagonal mixture.
    A sign on one laboratory is unaffected by shifting the other.
    """
    if modulus % 2 or len(shifts) != len(signs) or not shifts:
        raise ValueError("Use an even modulus and two aligned nonempty masks")
    if any(2 * shift % modulus for shift in shifts):
        raise ValueError("Translations must be involutions")
    if sum(shift * sign for shift, sign in zip(shifts, signs)) % 2 != 1:
        raise ValueError("The translation and sign must anticommute")
    if labels is None:
        labels = product(range(modulus), repeat=len(shifts))
    basis = {(x, x) for x in labels}
    if not basis or any(len(x) != len(shifts) or any(not 0 <= j < modulus for j in x) for x, _ in basis):
        raise ValueError("Use a nonempty set of compatible position labels")

    def apply(label, axis):
        if axis == "X":
            return tuple((x + shift) % modulus for x, shift in zip(label, shifts)), 1
        parity = sum(x * sign for x, sign in zip(label, signs)) % 2
        return label, (-1)**parity

    expectations = {}
    for a, b in product("XZ", repeat=2):
        total = 0
        for x, y in basis:
            out_x, sign_x = apply(x, a)
            out_y, sign_y = apply(y, b)
            if (out_x, out_y) in basis and (not dephased or (x, y) == (out_x, out_y)):
                total += sign_x * sign_y
        expectations[a + b] = Fraction(total, len(basis))
    return expectations


def invariant_relative_pairs(p, copies):
    """Count native local Weyl choices commuting with collective X and Z.

    Over F_p, a translation mask u and a phase mask v each have sum zero.
    A nonzero dot product gives a nontrivial commutator within the sector.
    """
    masks = [mask for mask in product(range(p), repeat=copies) if sum(mask) % p == 0]
    return sum(
        sum(a * b for a, b in zip(u, v)) % p != 0
        for u, v in product(masks, repeat=2)
    )


def main():
    turns = local_turns(Fraction(1, 6))
    print("r=1/6, local turns =", turns, "sum =", sum(turns.values()))
    print("N   local commutator exponents (mod N)         omitting one finite place")
    for n in (2, 3, 4, 6, 8, 9, 12, 30, 36, 60, 210):
        exponents = {name: place.phase(place.translate(0, 1), 1, n)
                     for name, place in places(n).items()}
        removed = {p: commutator_exponent(n, omit=(p,))
                   for p in prime_power_factors(n)}
        assert commutator_exponent(n) == 0 and all(removed.values())
        print(f"{n:3} {str(exponents):43} {removed}")
    for p in (2, 3, 5, 7):
        counts = [invariant_relative_pairs(p, copies) for copies in (1, 2, 3)]
        print(f"F_{p}: compatible noncommuting local mask pairs, 1–3 copies {counts}")
    for label, moments in (
        ("N=6, one pair of registers", qubit_correlations(6, (3,), (1,))),
        ("N=6, dephased control", qubit_correlations(6, (3,), (1,), dephased=True)),
        ("N=2, three copies, relative measurements", qubit_correlations(2, RELATIVE_SHIFT, RELATIVE_SIGN)),
        ("N=2, three copies, one collective orbit",
         qubit_correlations(2, RELATIVE_SHIFT, RELATIVE_SIGN, labels=((0, 0, 0), (1, 1, 1)))),
    ):
        # Alice X,Z; Bob (X+Z)/sqrt(2), (X-Z)/sqrt(2).
        coefficient = moments["XX"] + moments["ZZ"]
        print(f"{label}: {moments}; CHSH = {coefficient} sqrt(2) = {float(coefficient) * sqrt(2):.8f}")


if __name__ == "__main__":
    main()

"""Exact control for the nonperiodic valuation-parity set at a prime p."""

from fractions import Fraction


def valuation(n, p):
    if p < 2:
        raise ValueError("Use a prime p")
    if n == 0:
        raise ValueError("The valuation of zero is infinite")
    order = 0
    while n % p == 0:
        n //= p
        order += 1
    return order


def indicator(n, p):
    """Value at zero fixed to zero."""
    return int(n != 0 and valuation(n, p) % 2 == 0)


def density(p):
    return Fraction(p, p + 1)


def pair_correlation(shift, p):
    if shift == 0:
        return density(p)
    return density(p) - Fraction(1, (p + 1) * p**valuation(shift, p))


def fourier_amplitude(frequency, p):
    """Fourier–Bohr amplitude of the infinite sequence at a rational frequency."""
    denominator = Fraction(frequency).denominator
    exponent = valuation(denominator, p)
    if denominator != p**exponent:
        return Fraction(0)
    return density(p) * Fraction(-1, p)**exponent


def periodic_approximant(p, depth):
    return tuple(indicator(n, p) for n in range(p**depth))


def finite_correlation(cell, shift):
    return Fraction(sum(value * cell[(n + shift) % len(cell)]
                        for n, value in enumerate(cell)), len(cell))


def main():
    for p in (2, 3, 5, 7):
        frequencies = (Fraction(0), Fraction(1, p), Fraction(1, p**2))
        print(f"p={p}: density={density(p)}, correlations at 1,p,p²="
              f"{[str(pair_correlation(h, p)) for h in (1, p, p**2)]}")
        print(f"     amplitudes at 0,1/p,1/p²="
              f"{[str(fourier_amplitude(k, p)) for k in frequencies]}")
    print("A lattice translate multiplies amplitudes by phases, leaving all intensities unchanged.")


if __name__ == "__main__":
    main()

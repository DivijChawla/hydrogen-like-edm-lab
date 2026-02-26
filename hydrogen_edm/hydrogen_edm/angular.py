"""Angular factors and selection rules for spherical harmonics matrix elements."""

from __future__ import annotations

from math import sqrt


def z_selection_rule(l: int, m: int, l_p: int, m_p: int) -> bool:
    """Selection rule for z = r cos(theta)."""

    if m != m_p:
        return False
    return abs(l - l_p) == 1


def cos_theta_matrix_element(l: int, m: int, l_p: int, m_p: int) -> float:
    """<Y_l^m | cos(theta) | Y_{l'}^{m'}>."""

    if m != m_p:
        return 0.0

    if l_p == l + 1:
        num = (l + 1) ** 2 - m**2
        den = (2 * l + 1) * (2 * l + 3)
        return sqrt(num / den)

    if l_p == l - 1 and l > 0:
        num = l**2 - m**2
        den = (2 * l - 1) * (2 * l + 1)
        return sqrt(num / den)

    return 0.0


def parity_mixing_rule(l: int, l_p: int) -> bool:
    """Opposite parity condition for scalar radial * cos(theta)-like operators."""

    return (l + l_p) % 2 == 1

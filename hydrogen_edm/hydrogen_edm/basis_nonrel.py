"""Non-relativistic hydrogenic basis |n l m>."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True, order=True)
class NLmState:
    n: int
    l: int
    m: int

    @property
    def parity(self) -> int:
        return -1 if (self.l % 2) else 1


@dataclass
class NonRelBasis:
    """Container for hydrogenic |n l m> basis states."""

    z_nuc: int
    n_max: int
    states: tuple[NLmState, ...]

    def __post_init__(self) -> None:
        self.index = {state: i for i, state in enumerate(self.states)}

    def __len__(self) -> int:
        return len(self.states)

    def indices(
        self,
        *,
        n: int | None = None,
        l: int | None = None,
        m: int | None = None,
    ) -> list[int]:
        out: list[int] = []
        for i, s in enumerate(self.states):
            if n is not None and s.n != n:
                continue
            if l is not None and s.l != l:
                continue
            if m is not None and s.m != m:
                continue
            out.append(i)
        return out


def build_nlm_basis(
    n_max: int,
    *,
    z_nuc: int = 1,
    m_filter: Iterable[int] | None = None,
    l_max: int | None = None,
) -> NonRelBasis:
    """Build a truncated |n l m> basis up to n_max.

    Args:
        n_max: Maximum principal quantum number.
        z_nuc: Nuclear charge Z.
        m_filter: Optional subset of m values to keep.
        l_max: Optional global l cutoff (in addition to l < n).
    """

    keep_m = set(m_filter) if m_filter is not None else None
    states: list[NLmState] = []
    for n in range(1, n_max + 1):
        l_stop = n - 1
        if l_max is not None:
            l_stop = min(l_stop, l_max)
        for l in range(0, l_stop + 1):
            for m in range(-l, l + 1):
                if keep_m is not None and m not in keep_m:
                    continue
                states.append(NLmState(n=n, l=l, m=m))
    return NonRelBasis(z_nuc=z_nuc, n_max=n_max, states=tuple(states))


def basis_summary(basis: NonRelBasis) -> dict[str, int]:
    """Lightweight summary for CLI output."""

    max_l = max((s.l for s in basis.states), default=0)
    return {
        "Z": basis.z_nuc,
        "n_max": basis.n_max,
        "size": len(basis),
        "max_l": max_l,
    }


def states_for_n(basis: NonRelBasis, n: int) -> Sequence[NLmState]:
    return [s for s in basis.states if s.n == n]

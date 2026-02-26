"""Diagonalization and perturbation-theory helpers."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy import sparse
from scipy.sparse.linalg import eigsh


def _dense_eigh(h_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robust dense Hermitian eigensolver with fallback driver."""

    try:
        return linalg.eigh(h_arr, check_finite=True, driver="evr")
    except linalg.LinAlgError:
        # Enforce exact symmetry and retry with divide-and-conquer driver.
        h_sym = 0.5 * (h_arr + h_arr.T)
        return linalg.eigh(h_sym, check_finite=False, driver="evd")


def diagonalize(h, *, k: int | None = None):
    """Diagonalize dense/sparse Hermitian Hamiltonian."""

    if sparse.issparse(h):
        if k is None:
            h_arr = h.toarray()
            return _dense_eigh(h_arr)
        evals, evecs = eigsh(h, k=k, which="SA")
        order = np.argsort(evals)
        return evals[order], evecs[:, order]

    h_arr = np.asarray(h, dtype=float)
    return _dense_eigh(h_arr)


def adiabatic_index(evecs: np.ndarray, reference_basis_index: int) -> int:
    """Pick eigenstate with largest overlap to the chosen basis ket."""

    overlaps = np.abs(evecs[reference_basis_index, :]) ** 2
    return int(np.argmax(overlaps))


def first_order_state_correction(
    energies: np.ndarray,
    perturbation: np.ndarray,
    target_index: int,
) -> np.ndarray:
    """Return first-order coefficients c_n for |psi^(1)> = sum_n c_n |n>, n!=target."""

    e0 = energies[target_index]
    coeff = np.zeros_like(energies, dtype=float)
    for n in range(len(energies)):
        if n == target_index:
            continue
        denom = e0 - energies[n]
        if abs(denom) < 1e-14:
            continue
        coeff[n] = perturbation[n, target_index] / denom
    return coeff


def second_order_energy_shift(
    energies: np.ndarray,
    perturbation: np.ndarray,
    target_index: int,
) -> float:
    """Standard non-degenerate second-order shift."""

    e0 = energies[target_index]
    shift = 0.0
    for n in range(len(energies)):
        if n == target_index:
            continue
        denom = e0 - energies[n]
        if abs(denom) < 1e-14:
            continue
        shift += (abs(perturbation[n, target_index]) ** 2) / denom
    return float(shift)


def induced_dipole_from_mixing(
    energies: np.ndarray,
    z_op: np.ndarray,
    odd_perturbation: np.ndarray,
    target_index: int,
) -> float:
    """d = -2 sum_n <0|z|n><n|V_odd|0>/(E0-En), atomic units."""

    e0 = energies[target_index]
    total = 0.0
    for n in range(len(energies)):
        if n == target_index:
            continue
        denom = e0 - energies[n]
        if abs(denom) < 1e-14:
            continue
        total += z_op[target_index, n] * odd_perturbation[n, target_index] / denom
    return float(-2.0 * total)

"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import Tuple
from typing import Dict, Any
from molbar.utils.vector import Vector

# ----- hard-coded scalars -----
_THR  = 0.7500
_NEXP = 2.8363 
_A1   = 3.1676
_A0   = -5.8445

def _identify_peaks(energies: np.ndarray) -> Tuple[int, int]:
    """
    Returns (idx_min, idx_second_max) with the same plateau behavior as your torch code.
    energies: (S,)
    """
    e = energies.reshape(-1)
    idx_min = int(np.argmin(e))
    e_prev = np.roll(e,  1)
    e_next = np.roll(e, -1)
    rising     = e > e_prev
    falling    = e > e_next
    flat_right = (e == e_next)
    peak_mask  = (rising & falling) | (rising & flat_right & (~np.roll(flat_right, 1)))
    peak_idx = np.nonzero(peak_mask)[0]
    if peak_idx.size < 2:
        return idx_min, idx_min
    order = np.argsort(e[peak_idx])[::-1]  # descending by height
    return idx_min, int(peak_idx[order[1]])

class StericModel:
    """
    Single-molecule, production-only NumPy model.
    Inputs:
      positions: (S, N, 3) snapshots
      numbers:   (N,)      atomic numbers (1..max_Z)
    API:
      forward(...) -> scalar logit
      predict(...) -> bool
    """
    def __init__(self, config: Dict[str, Any]):
        self.rcov = np.array(config["covalent_radii"]["values"])
        self.rcov[5] = 0.8917
        self.rcov[34] = 0.9998
        self.thr = _THR

    def _lj_energies(self, positions: np.ndarray, numbers: np.ndarray) -> np.ndarray:
        """
        positions : (S, N, 3)
        numbers   : (N,)
        returns   : (S,)
        """
        n_atoms = positions.shape[1]
        pos = np.asarray(positions, dtype=np.float32)
        r = self.rcov[numbers-1].astype(np.float32)      # (N,)
        vdw = (r[:, None] + r[None, :]).astype(np.float32)       # (N,N)
        diff = pos[:, :, np.newaxis, :] - pos[:, np.newaxis, :, :]  # (n_snapshots, n_atoms, n_atoms, 3)
        rij = np.sqrt(np.sum(diff**2, axis=-1))
        rij[:, np.arange(n_atoms), np.arange(n_atoms)] = 1.0
        ratio = np.clip(vdw[np.newaxis, :, :] / rij, a_min=1e-2, a_max=None) # (S,N,N)
        lj = np.power(ratio, _NEXP, dtype=np.float32)            # (S,N,N)
        return lj.sum(axis=(1, 2), dtype=np.float32)             # (S,)

    def compute_lj_barrier(self, positions: np.ndarray, numbers: np.ndarray, dihedrals: np.ndarray=None) -> float:
        E = self._lj_energies(positions, numbers)                 # (S,)
        i_min, i_2ndmax = _identify_peaks(E)
        if dihedrals:
            #Check dihedrals of minimum structure, if they are close to 0 or 180, no barrier
            for dihedral in dihedrals:
                pos = positions[i_min, dihedral, :]
                theta = abs(Vector(pos).calculate_dihedral())
                if abs(theta) < 45.0 or abs(theta - 180.0) < 45.0:
                    return 0.0
        return float(E[i_2ndmax] - E[i_min])

    def forward(self, positions: np.ndarray, numbers: np.ndarray, dihedrals: np.ndarray=None) -> float:
        barrier = self.compute_lj_barrier(positions, numbers, dihedrals)
        return float(_A1 * barrier + _A0)

    def predict(self, positions: np.ndarray, numbers: np.ndarray, dihedrals: np.ndarray=None) -> Tuple[bool, float]:
        logit = self.forward(positions, numbers, dihedrals)
        prob = 1.0 / (1.0 + np.exp(-logit, dtype=np.float32))
        return bool(prob > self.thr), prob
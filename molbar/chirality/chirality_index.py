"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
import molbar.chirality.opd as opd
from molbar.utils.symcheck import SymCheck
from scipy.spatial.transform import Rotation


class AbsoluteConfIndex:
    """Class for calculating absolute configuration indices of molecular structures."""

    def __init__(self, optimized_geometry, priorities, core_indices=None):
        """
        Initialize the AbsoluteConfIndex calculator.

        Parameters
        ----------
        optimized_geometry : np.ndarray
            The optimized geometry of the molecule (n_atoms x 3).
        priorities : np.ndarray
            The priorities of the atoms (n_atoms,).
        core_indices : np.ndarray, optional
            The indices of the core atoms. If None, uses the first atom as core.
        """
        self.optimized_geometry = np.asarray(optimized_geometry, dtype=float)
        self.priorities = np.asarray(priorities, dtype=float)
        
        # If core_indices not specified, use the first atom as the core
        if core_indices is None:
            self.core_indices = np.array([0])
        else:
            self.core_indices = np.asarray(core_indices)
        
        self.n_atoms = len(optimized_geometry)
        self.n_core = len(self.core_indices)

    def get_absconf_index(self) -> int:
        """
        Determine absolute configuration index based on molecular structure.
        
        Uses different methods depending on the molecular structure:
        - For 4 atoms with 1 core: Bannwarth tetrahedral method
        - For 5 atoms with 1 core: Bannwarth pyramidal method  
        - For larger molecules: ODP method

        Returns
        -------
        int
            Chirality index: +1 (R), -1 (S), or 0 (achiral)
        """
        if (self.n_atoms == 4) or (self.n_atoms == 5) and (self.n_core == 1):
            return self._get_bannwarth_index()
        elif self.n_atoms > 2:
            return self._get_odp()
        else:
            return 0

    def _get_odp(self) -> int:
        """
        Calculate absolute configuration index using the ODP method.
        
        Based on: M. Osipov, B. Pickup, D. Dunmur, Mol. Phys. 1995, 84, 1193–1206.

        Returns
        -------
        int
            ODP chirality index: +1, -1, or 0
        """
        if not self._is_chiral():
            return 0
            
        # Prepare data for Fortran routine
        fgeometry = np.asfortranarray(self.optimized_geometry).transpose()
        fpriorities = np.asfortranarray(self.priorities)
        
        # Calculate ODP index
        G_os = opd.opd.get_index(self.n_atoms, fgeometry, fpriorities)
        
        # Return discrete chirality index
        if G_os > 1e-6:
            return 1
        elif G_os < -1e-6:
            return -1
        else:
            return 0

    def _get_bannwarth_index(self) -> int:
        """
        Calculate chirality index for tetrahedral and pyramidal structures.
        
        Uses the determinant of vectors from the core atom to the three
        highest priority adjacent atoms.

        Returns
        -------
        int
            Chirality index: +1, -1, or 0
        """
        if self.n_core != 1:
            return 0
            
        core_index = self.core_indices[0]
        
        # Get vectors from core to adjacent atoms
        adjacent_coords = []
        adjacent_priorities = []
        
        for i in range(self.n_atoms):
            if i != core_index:
                adjacent_coords.append(self.optimized_geometry[i] - self.optimized_geometry[core_index])
                adjacent_priorities.append(self.priorities[i])
        
        adjacent_coords = np.array(adjacent_coords)
        adjacent_coords /= np.linalg.norm(adjacent_coords, axis=1)[:, np.newaxis]
        adjacent_priorities = np.array(adjacent_priorities)
        # Check for unique priorities
        if len(set(adjacent_priorities)) != len(adjacent_priorities):
            return 0
            
        # Select three highest priority atoms
        top_indices = np.argsort(-adjacent_priorities)[:3]
        top_coords = adjacent_coords[top_indices]
        
        # Calculate determinant of all three vectors
        det = np.linalg.det(top_coords)
        # Return chirality based on determinant sign
        if det > 0.5:
            return 1
        elif det < -0.5:
            return -1
        else:
            return 0

    def _is_chiral(self) -> bool:
        """
        Check if the molecule is potentially chiral using symmetry analysis.

        Returns
        -------
        bool
            True if molecule is chiral, False otherwise
        """
        symcheck = SymCheck(self.optimized_geometry, self.priorities)
        
        if not symcheck.check_for_possible_chiral():
            return False
            
        # Get aligned coordinates
        centered_coordinates = symcheck.return_aligned_coords()
        centered_coordinates_inverted = -1 * centered_coordinates.copy()
        
        # Try to align inverted structure with original
        R, _ = Rotation.align_vectors(centered_coordinates, centered_coordinates_inverted)
        coordinates_inverted_rotated = R.apply(centered_coordinates_inverted)
        
        # Calculate RMSD between original and inverted-rotated structures
        rmsd = np.sqrt(
            np.sum((centered_coordinates - coordinates_inverted_rotated) ** 2) / len(centered_coordinates)
        )
        
        # If RMSD is small, structures are superimposable (achiral)
        return rmsd >= 0.3


def get_chirality_index(coordinates, priorities, core_indices=None, eta_ligands=None) -> int:
    """
    Calculate the chirality index of a molecular structure.

    Parameters
    ----------
    coordinates : array_like
        Atomic coordinates (n_atoms x 3)
    priorities : array_like
        Atomic weights or priorities (n_atoms,)
    core_indices : array_like, optional
        Indices of core atoms for specialized methods

    Returns
    -------
    int
        Chirality index: +1 (R), -1 (S), or 0 (achiral)
    """
    if eta_ligands and len(eta_ligands) > 0:
        # Merge positions of eta-ligands into single points
        mean_ligand_position = [coordinates[ligand].mean(axis=0) for ligand in eta_ligands]
        coordinates = np.vstack([
            coordinates[i] for i in range(len(coordinates)) if all(i not in ligand for ligand in eta_ligands)
        ] + mean_ligand_position)
        priorities = np.array([
            priorities[i] for i in range(len(priorities)) if all(i not in ligand for ligand in eta_ligands)
        ] + [max(priorities[ligand]) for ligand in eta_ligands])
        reordering = []
        for i in range(len(coordinates)):
            if not any(i in ligand for ligand in eta_ligands):
                reordering.append(i)
        # Core indices cannot be in eta_ligands, so ignore them 
        core_indices = [reordering.index(idx) for idx in core_indices if idx in reordering]

    calculator = AbsoluteConfIndex(coordinates, priorities, core_indices)
    G0 = calculator.get_absconf_index()
    return G0
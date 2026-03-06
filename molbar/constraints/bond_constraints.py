"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from molbar.molecule.molecule import Molecule
from molbar.data.config import config

rcov = np.array(config.config_data["covalent_radii"]["values"])

def _define_bond_constraints(mol: Molecule):
    """
    Define bond length constraints for all bonds in a molecule efficiently.
    
    This optimized implementation uses vectorized operations to process
    bonds more efficiently than the original loop-based approach.
    
    Args:
        mol (Molecule): The molecule object containing connectivity matrix and atomic data
    """
    # Get upper triangular part of connectivity matrix to avoid duplicate bonds
    upper_triangle = np.triu(mol.cn_matrix, k=1)
    bond_indices = np.where(upper_triangle)
    
    if len(bond_indices[0]) == 0:
        return  # No bonds to process
    
    # Extract bond atom pairs efficiently
    i_atoms = bond_indices[0]
    j_atoms = bond_indices[1]
    
    # Calculate distances vectorized
    distances = rcov[mol.atomic_numbers[i_atoms]-1] + rcov[mol.atomic_numbers[j_atoms]-1]
    
    # Create bond constraints using vectorized operations
    bond_constraints = [
        {
            "nodes": np.array([i, j]),
            "distance": distance
        }
        for i, j, distance in zip(i_atoms, j_atoms, distances)
    ]
    
    # Update molecule constraints
    mol.bond_constraints.extend(bond_constraints)

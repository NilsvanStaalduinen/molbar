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

def _get_ring_constraint(mol: Molecule, ring: np.ndarray) -> list:
    """
    Generate dihedral constraints for a single ring to maintain planarity.
    
    For each atom in the ring, creates a dihedral angle constraint using the
    atom and its three neighbors (previous, current, next, next+1) to constrain
    ring planarity. Skips constraints for double/triple bonds (bo_matrix > 1.15).
    
    Args:
        mol (Molecule): Molecule object with bo_matrix attribute
        ring (np.ndarray): Array of atom indices forming the ring
        
    Returns:
        list: List of dihedral constraint dictionaries with 'nodes' and 'dihedral' keys
    """
    if len(ring) <= 3:
        return []
    
    ring_size = len(ring)
    dihedral_constraints = []
    
    # Vectorized approach: create arrays of indices
    indices = np.arange(ring_size)
    
    # Calculate neighbor indices using modular arithmetic
    atom1_indices = (indices - 1) % ring_size
    atom2_indices = indices
    atom3_indices = (indices + 1) % ring_size
    atom4_indices = (indices + 2) % ring_size
    
    # Extract atom numbers
    atom1_atoms = ring[atom1_indices]
    atom2_atoms = ring[atom2_indices]  
    atom3_atoms = ring[atom3_indices]
    atom4_atoms = ring[atom4_indices]
    
    # Check bond orders vectorized - skip if bo_matrix[atom2, atom3] > 1.15
    bond_orders = mol.bo_matrix[atom2_atoms, atom3_atoms]
    valid_constraints = bond_orders <= 1.24
    
    # Create constraints for valid entries
    for i in np.where(valid_constraints)[0]:
        dihedral_constraints.append({
            "nodes": np.array([atom1_atoms[i], atom2_atoms[i], 
                              atom3_atoms[i], atom4_atoms[i]]),
            "dihedral": 0.0,
        })
    
    return dihedral_constraints


def _define_ring_constraints(mol: Molecule) -> None:
    """
    Define dihedral constraints for all rings in a molecule to maintain planarity.
    
    Processes all rings larger than 3 atoms and creates dihedral constraints
    to maintain ring planarity. These constraints help preserve the structural
    integrity of cyclic systems during molecular dynamics or optimization.
    
    Args:
        mol (Molecule): Molecule object to add constraints to (modified in-place)
                       Must have attributes: rings, ring_sizes, bo_matrix, dihedral_constraints
    """
    if not hasattr(mol, 'rings') or not mol.rings:
        return
    
    if not hasattr(mol, 'ring_sizes'):
        # Calculate ring sizes if not available
        mol.ring_sizes = [len(ring) for ring in mol.rings]
    
    if not hasattr(mol, 'dihedral_constraints'):
        mol.dihedral_constraints = []
    
    # Process rings efficiently - filter by size first
    valid_rings = [(ring, size) for ring, size in zip(mol.rings, mol.ring_sizes) if size > 3]
    
    ring_constraints = []
    # Process all valid rings
    for ring, ring_size in valid_rings:
        ring_constraint = _get_ring_constraint(mol, ring)
        ring_constraints.extend(ring_constraint)

    mol.dihedral_constraints.extend(ring_constraints)
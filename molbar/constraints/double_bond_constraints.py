"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import List, Dict
from molbar.utils.vector import Vector
from molbar.utils.logger import logger

def _define_double_bond_constraints(mol) -> None:
    """
    Define dihedral constraints for double bonds in a molecule.
    
    This function identifies double bonds (bond order > 1.15) and creates dihedral
    constraints to maintain planarity around the double bond. Only atoms with
    appropriate geometry classes are considered.
    
    Args:
        mol: Molecule object with the following required attributes:
            - bo_matrix: Bond order matrix (n_atoms x n_atoms)
            - geometry_classes: Array of geometry class strings for each atom
            - rigidity_matrix: Rigidity matrix (n_atoms x n_atoms) - modified in place
            - input_dihedral: List of user-defined dihedral constraints
            - dihedral_constraints: List of dihedral constraints - modified in place
            - neighbors: List of neighbor indices for each atom
            - metal_atoms: Array of metal atom indices
            - coordinates: Array of atomic coordinates (n_atoms x 3)
    
    Returns:
        None: Modifies mol.dihedral_constraints and mol.rigidity_matrix in place
    
    Note:
        - Double bonds are identified by bond order > 1.15
        - Only considers atoms with geometry classes: trigonal_planar, bent, t_shaped
        - Skips bonds involving atoms already in input_dihedral constraints
        - Updates rigidity matrix for bonds with inappropriate geometry
    """
    if not hasattr(mol, 'dihedral_constraints'):
        mol.dihedral_constraints = []
    
    dihedral_constraints = []
    allowed_geometry_classes = {"trigonal_planar", "bent", "t_shaped"}  # Use set for O(1) lookup
    
    # Find double bonds using upper triangular matrix to avoid duplicates
    double_bond_indices = np.argwhere(np.triu(mol.bo_matrix) > 1.25)
    
    if len(double_bond_indices) == 0:
        return
    
    for double_bond in double_bond_indices:
        atom1_idx, atom2_idx = double_bond[0], double_bond[1]
        
        # Check if both atoms have allowed geometry classes
        if (mol.geometry_classes[atom1_idx] not in allowed_geometry_classes or 
            mol.geometry_classes[atom2_idx] not in allowed_geometry_classes):
            if (atom1_idx in mol.ring_atoms and atom2_idx in mol.ring_atoms):
                continue  # Skip if both atoms are in a ring
            else:
                # Remove rigidity for this bond
                mol.rigidity_matrix[atom1_idx, atom2_idx] = 0
                mol.rigidity_matrix[atom2_idx, atom1_idx] = 0
                continue
        # Check if one atom is N-H group, if so, skip this bond
        #if (mol.geometry_classes[atom1_idx] == "bent" and mol.atomic_numbers[atom1_idx] == 7 and (sum([at == 1 for at in mol.atomic_numbers[mol.neighbors[atom1_idx]]]) == 1)) or \
        #   (mol.geometry_classes[atom2_idx] == "bent" and mol.atomic_numbers[atom2_idx] == 7 and (sum([at == 1 for at in mol.atomic_numbers[mol.neighbors[atom2_idx]]]) == 1)):
        #    if (atom1_idx in mol.ring_atoms and atom2_idx in mol.ring_atoms):
        #        continue  # Skip if both atoms are in a ring
        #    else:
        #        # Remove rigidity for this bond
        #        mol.rigidity_matrix[atom1_idx, atom2_idx] = 0
        #        mol.rigidity_matrix[atom2_idx, atom1_idx] = 0
        #        continue
        # Check if this bond is already constrained by user input
        double_bond_set = {atom1_idx, atom2_idx}
        if any(double_bond_set.issubset(set(dihedral)) for dihedral in mol.input_dihedral):
            continue
        
        # Generate dihedral constraints for this double bond
        new_constraints = _define_double_bond_constraint(mol, double_bond)
        dihedral_constraints.extend(new_constraints)
    
    mol.dihedral_constraints.extend(dihedral_constraints)

def _define_double_bond_constraint(mol, double_bond: np.ndarray) -> List[Dict[str, np.ndarray]]:
    """
    Define dihedral constraints for a specific double bond.
    
    This function generates dihedral constraints for all possible dihedral angles
    around a double bond. For each combination of neighbors on either side of the
    double bond, it calculates the current dihedral angle and finds the closest
    ideal planar angle (-180°, 0°, or 180°).
    
    Args:
        mol: Molecule object with coordinates, neighbors, and metal_atoms attributes
        double_bond: Array of two atom indices forming the double bond [atom2, atom3]
    
    Returns:
        List of dictionaries, each containing:
            - 'nodes': numpy array of 4 atom indices [atom1, atom2, atom3, atom4]
            - 'dihedral': target dihedral angle in radians
    
    Note:
        - Skips dihedrals involving metal atoms
        - Chooses ideal angle closest to current dihedral angle
        - Ideal angles are -180°, 0°, and 180° (converted to radians)
    """
    atom2, atom3 = double_bond[0], double_bond[1]
    dihedral_constraints = []
    
    # Get neighbors excluding the double bond atoms
    first_neighbors = [atom for atom in mol.neighbors[atom2] if atom != atom3]
    second_neighbors = [atom for atom in mol.neighbors[atom3] if atom != atom2]
    
    # Skip if no neighbors available
    if not first_neighbors or not second_neighbors:
        return dihedral_constraints
    
    # Pre-convert metal atoms to set for O(1) lookup
    metal_atoms_set = set(mol.metal_atoms) if hasattr(mol, 'metal_atoms') and len(mol.metal_atoms) > 0 else set()
    
    for atom1 in first_neighbors:
        if atom1 in metal_atoms_set:
            continue
            
        for atom4 in second_neighbors:
            if atom4 in metal_atoms_set:
                continue
            
            atoms = np.array([atom1, atom2, atom3, atom4], dtype=int)
            
            try:
                # Calculate current dihedral angle
                real_dihedral = Vector(mol.coordinates[atoms]).calculate_dihedral()
                
                # Find closest ideal angle using vectorized calculation
                ideal_angles_deg = np.array([-180.0, 0.0, 180.0])
                deviations = np.abs(ideal_angles_deg - real_dihedral)
                closest_idx = np.argmin(deviations)
                ideal_dihedral_deg = ideal_angles_deg[closest_idx]
                ideal_dihedral_rad = ideal_dihedral_deg * np.pi / 180.0
                
                dihedral_constraints.append({
                    "nodes": atoms,
                    "dihedral": ideal_dihedral_rad
                })
                
            except (ValueError, IndexError):
                # Skip this dihedral if calculation fails
                continue
    
    return dihedral_constraints
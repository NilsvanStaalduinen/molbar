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


def _is_valid_allene_center(mol, atom_idx: int, neighbors: np.ndarray, ring_atoms_set: set) -> bool:
    """
    Check if an atom is a valid allene center.
    
    Args:
        mol: Molecule object
        atom_idx: Index of the potential allene center atom
        neighbors: Array of neighbor atom indices
        ring_atoms_set: Set of ring atom indices
    
    Returns:
        bool: True if atom is a valid allene center
    """
    if len(neighbors) != 2:
        return False

    # Check if any of the allene atoms are in rings
    if (atom_idx in ring_atoms_set or 
        neighbors[0] in ring_atoms_set or 
        neighbors[1] in ring_atoms_set):
        return False
    
    # Check bond orders (should be double bonds in the bo_matrix for C=C=C)
    if (mol.bo_matrix[atom_idx, neighbors[0]] < 1.24 or 
        mol.bo_matrix[atom_idx, neighbors[1]] < 1.24):
        return False
    
    # Check geometry classes of neighbors (should be trigonal_planar)
    if (mol.geometry_classes[neighbors[0]] != "trigonal_planar" or
        mol.geometry_classes[neighbors[1]] != "trigonal_planar"):
        return False
    
    return True


def _update_rigidity_matrix(mol, atom_idx: int, neighbors: np.ndarray, rigidity_value: int) -> None:
    """
    Update rigidity matrix for allene bonds.
    
    Args:
        mol: Molecule object
        atom_idx: Index of the central atom
        neighbors: Array of neighbor atom indices
        rigidity_value: Value to set in rigidity matrix (0 or 1)
    """
    if len(neighbors) == 2:
        mol.rigidity_matrix[atom_idx, neighbors[0]] = rigidity_value
        mol.rigidity_matrix[atom_idx, neighbors[1]] = rigidity_value
        mol.rigidity_matrix[neighbors[0], atom_idx] = rigidity_value
        mol.rigidity_matrix[neighbors[1], atom_idx] = rigidity_value


def _define_allene_bond_constraints(mol) -> None:
    """
    Define dihedral constraints for allene functional groups in a molecule.
    
    This function identifies allene structures (C=C=C with orthogonal pi systems) and
    creates appropriate dihedral constraints to maintain their characteristic geometry.
    Allenes require specific constraints to preserve the orthogonal arrangement of
    their terminal substituents.
    
    Args:
        mol: Molecule object with the following required attributes:
            - elements: Array of element symbols for each atom
            - geometry_classes: Array of geometry class strings for each atom
            - neighbors: List of neighbor indices for each atom
            - bo_matrix: Bond order matrix (n_atoms x n_atoms)
            - rigidity_matrix: Rigidity matrix (n_atoms x n_atoms) - modified in place
            - ring_atoms: Set/array of atoms that are part of rings
            - dihedral_constraints: List of dihedral constraints - modified in place
            - coordinates: Array of atomic coordinates (n_atoms x 3)
            - metal_atoms: Array of metal atom indices
    
    Returns:
        None: Modifies mol.dihedral_constraints and mol.rigidity_matrix in place
    
    Note:
        - Allenes are identified by carbon atoms with linear_cn2 geometry
        - Both neighboring atoms must have trigonal_planar geometry
        - Both bonds to the central carbon must be double bonds (bo = 2)
        - Ring atoms are excluded from allene constraint generation
        - Updates rigidity matrix based on allene validity
    """
    if not hasattr(mol, 'dihedral_constraints'):
        mol.dihedral_constraints = []
    
    dihedral_constraints = []
    
    # Pre-compute sets for efficient lookup
    ring_atoms_set = set(mol.ring_atoms) if hasattr(mol, 'ring_atoms') else set()
    
    # Vectorized approach: find carbon atoms with linear_cn2 geometry
    elements_array = np.array(mol.elements)
    geometry_classes_array = np.array(mol.geometry_classes)
    
    carbon_mask = elements_array == "C"
    linear_cn2_mask = geometry_classes_array == "linear_cn2"
    candidate_mask = carbon_mask & linear_cn2_mask
    
    candidate_indices = np.where(candidate_mask)[0]
    
    for atom_idx in candidate_indices:
        neighbors = mol.neighbors[atom_idx]
        
        # Validate allene structure
        if not _is_valid_allene_center(mol, atom_idx, neighbors, ring_atoms_set):
            # Not a valid allene - set rigidity to 0
            if atom_idx not in ring_atoms_set:
                _update_rigidity_matrix(mol, atom_idx, neighbors, rigidity_value=0)
            continue
        
        # Valid allene - set rigidity to 1 and generate constraints
        _update_rigidity_matrix(mol, atom_idx, neighbors, rigidity_value=1)
        allene_atoms = [neighbors[0], atom_idx, neighbors[1]]
        new_constraints = _define_allene_constraint(mol, allene_atoms)
        dihedral_constraints.extend(new_constraints)
    
    mol.dihedral_constraints.extend(dihedral_constraints)

    if logger.level <= 10:  # DEBUG level
        logger.debug("Defined %d allene dihedral constraints", len(dihedral_constraints))
        if len(dihedral_constraints) == 0:
            return
        logger.debug("Following allene dihedral constraints with canonical labels (not equal to atomic orders):")
        nodes = np.array([c['nodes'] for c in dihedral_constraints])
        dihedral = np.array([c['dihedral'] for c in dihedral_constraints])
        canon_label = np.sort(mol.priorities[nodes],axis=1)
        sorting_matrix = np.zeros((canon_label.shape[0], canon_label.shape[1]+1))
        sorting_matrix[:, :-1] = canon_label
        sorting_matrix[:, -1] = dihedral
        sort_indices = np.lexsort((sorting_matrix[:, 4], sorting_matrix[:, 3], sorting_matrix[:, 2], sorting_matrix[:, 1], sorting_matrix[:, 0]))
        canon_nodes = canon_label[sort_indices]
        canon_dihedrals = dihedral[sort_indices]
        for n, d in zip(canon_nodes, canon_dihedrals):
            logger.debug("Allene dihedral constraint: atoms %s with dihedral %.4f", n, d)
    
    
    
def _define_allene_constraint(mol, allene_atoms: List[int]) -> List[Dict[str, np.ndarray]]:
    """
    Generate dihedral constraints for a specific allene structure.
    
    This function creates dihedral constraints for an allene functional group to maintain
    the orthogonal arrangement of substituents. Allenes require dihedral angles of ±90°
    to preserve their characteristic twisted geometry.
    
    Args:
        mol: Molecule object with coordinates, neighbors, and metal_atoms attributes
        allene_atoms: List of three atom indices [terminal1, central, terminal2]
    
    Returns:
        List[Dict]: List of dihedral constraint dictionaries, each containing:
            - "nodes": np.ndarray of 4 atom indices defining the dihedral
            - "dihedral": float dihedral angle in radians (±π/2 for allenes)
    
    Note:
        - Skips metal atoms as they can have different coordination geometries
        - Returns empty list if deviation from ideal angles exceeds 45°
        - Updates rigidity matrix to 0 if structure is too distorted
        - Ideal allene dihedral angles are ±90° (±π/2 radians)
    """
    if len(allene_atoms) != 3:
        return []
    
    atom2, central_atom, atom3 = allene_atoms
    dihedral_constraints = []
    
    # Get neighbors excluding the allene atoms themselves
    first_neighbors = [atom for atom in mol.neighbors[atom2] if atom not in allene_atoms]
    second_neighbors = [atom for atom in mol.neighbors[atom3] if atom not in allene_atoms]
    
    # Early return if no suitable neighbors
    if not first_neighbors or not second_neighbors:
        return dihedral_constraints
    
    # Pre-compute metal atoms set for efficient lookup
    metal_atoms_set = set(mol.metal_atoms) if hasattr(mol, 'metal_atoms') else set()
    
    # Ideal allene dihedral angles (±90°)
    ideal_angles_deg = np.array([90.0, -90.0])
    ideal_angles_rad = ideal_angles_deg * np.pi / 180.0
    
    # Process all combinations of first and second neighbors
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
                
                # Find closest ideal allene angle using vectorized calculation
                deviations = np.abs(ideal_angles_deg - real_dihedral)
                closest_idx = np.argmin(deviations)
                ideal_dihedral_deg = ideal_angles_deg[closest_idx]
                ideal_dihedral_rad = ideal_angles_rad[closest_idx]
                
                # Check if deviation is acceptable
                abs_deviation = np.abs(ideal_dihedral_deg - real_dihedral)
                if abs_deviation > 45.0:
                    # Structure too distorted - remove rigidity
                    mol.rigidity_matrix[atom2, central_atom] = 0
                    mol.rigidity_matrix[atom3, central_atom] = 0
                    mol.rigidity_matrix[central_atom, atom2] = 0
                    mol.rigidity_matrix[central_atom, atom3] = 0
                    return []
            
                dihedral_constraints.append({
                    "nodes": atoms,
                    "dihedral": ideal_dihedral_rad
                })
                
            except (ValueError, IndexError):
                # Skip if dihedral calculation fails
                continue
    
    return dihedral_constraints        
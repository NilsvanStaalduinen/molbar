"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import List, Dict, Tuple
from itertools import permutations
from scipy.spatial.transform import Rotation
from molbar.molecule.molecule import Molecule
from molbar.data.config import config
import warnings


def _define_geometry_constraints(mol: Molecule) -> None:
    """
    Define geometry constraints for a molecule efficiently.
    
    Args:
        mol: Molecule object to process (modified in-place)
    """
    angle_constraints = []
    dihedral_constraints = []
    
    # Pre-compute covalent connectivity matrix
    covalent_cn_matrix = (mol.cn_matrix > 0.5).astype(bool)
    
    # Build neighbor lists efficiently
    neighbor_lists = _build_neighbor_lists(covalent_cn_matrix)
    
    # Process each atom
    for atom_idx in range(mol.n_atoms):
        if atom_idx in mol.metal_atoms:
            # Use full connectivity for metal atoms
            neighbors = mol.neighbors[atom_idx]
            local_atoms = np.array([atom_idx] + list(neighbors))
            coordinates = mol.coordinates[local_atoms]
            cn_matrix = mol.cn_matrix[np.ix_(local_atoms, local_atoms)]
        else:
            # Use covalent connectivity for organic atoms
            neighbors = neighbor_lists[atom_idx]
            if len(neighbors) == 0:
                continue
                
            local_atoms = np.array([atom_idx] + list(neighbors))
            coordinates = mol.coordinates[local_atoms]
            cn_matrix = covalent_cn_matrix[np.ix_(local_atoms, local_atoms)]
        
        # Generate constraints for this atom
        angle_constraint, dihedral_constraint = _define_geometry_constraint_optimized(
            mol, local_atoms, coordinates, cn_matrix
        )
        
        if len(angle_constraint) > 0:
            angle_constraints.extend(angle_constraint)
        if len(dihedral_constraint) > 0:
            dihedral_constraints.extend(dihedral_constraint)

    # Update molecule constraints
    mol.angle_constraints.extend(angle_constraints)
    mol.dihedral_constraints.extend(dihedral_constraints)

def _build_neighbor_lists(cn_matrix: np.ndarray) -> List[np.ndarray]:
    """
    Build neighbor lists efficiently.
    
    Args:
        cn_matrix: Boolean connectivity matrix
        
    Returns:
        List of neighbor arrays for each atom
    """
    n_atoms = len(cn_matrix)
    neighbor_lists = []
    
    for i in range(n_atoms):
        neighbors = np.where(cn_matrix[i])[0]
        neighbor_lists.append(neighbors)
    
    return neighbor_lists


def _define_geometry_constraint_optimized(
    mol: Molecule, 
    atoms: np.ndarray, 
    coordinates: np.ndarray, 
    cn_matrix: np.ndarray
) -> Tuple[List[Dict], List[Dict]]:
    """
    Define geometry constraints for a local atom environment (optimized version).
    
    Args:
        mol: Molecule object
        atoms: Local atom indices
        coordinates: Local coordinates
        cn_matrix: Local connectivity matrix
        
    Returns:
        Tuple of (angle_constraints, dihedral_constraints)
    """
    ligands = _get_ligands_optimized(cn_matrix)
    
    if len(ligands) <= 1:
        return [], []
    
    # Compute normalized coordinates efficiently
    coordinates_norm = _compute_normalized_coordinates(coordinates, ligands)

    # Get geometry class
    central_atom = atoms[0]
    geometry_class = mol.geometry_classes[central_atom].split("/")[0]
    
    if geometry_class == "coulomb":
        return [], []
    
    # Get reference geometry
    try:
        reference = config.get("geometry")["ideal_geometries"][geometry_class]
    except (KeyError, TypeError):
        return [], []
    
    # Get best order for matching, idx in atoms to local
    best_order = _get_best_order(mol, coordinates_norm, reference, geometry_class)
    global_ligands = [atoms[ligand] for ligand in ligands]
    global_ligands_sorted = [global_ligands[i-1] for i in best_order[1:]]

    angle_constraints = _generate_angle_constraints(
        atoms[0], global_ligands_sorted, reference
    )
    
    # Generate dihedral constraints efficiently
    if geometry_class in ["trigonal_planar", "trigonal_pyramidal"] and len(atoms) == 4:
        dihedral_constraints = _generate_dihedral_constraints(
            atoms[0], global_ligands_sorted, reference
        )
    elif geometry_class == "square_planar" and len(atoms) == 5:
        dihedral_constraints = _generate_dihedral_constraints(
            atoms[0], global_ligands_sorted, reference
        )
    elif geometry_class == "tetrahedral" and len(atoms) == 5:
        n_not_in_rings = sum(1 for atom in atoms if sum(atom in ring for ring in mol.rings) == 0)
        if n_not_in_rings == 1:  # Only generate dihedral constraints if
            dihedral_constraints = _generate_dihedral_constraints(
                atoms[0], global_ligands_sorted, reference
            )
        else:
            dihedral_constraints = []
    else:
        dihedral_constraints = []
    
    return angle_constraints, dihedral_constraints


def _get_ligands_optimized(cn_matrix: np.ndarray) -> List[List[int]]:
    """
    Get ligands using efficient connected components algorithm.
    
    Args:
        cn_matrix: Connectivity matrix
        
    Returns:
        List of ligand groups
    """
    n_atoms = cn_matrix.shape[0]
    
    # Remove central atom (index 0) connections
    modified_matrix = cn_matrix.copy().astype(bool)
    modified_matrix[0, :] = False
    modified_matrix[:, 0] = False
    
    # Find connected components using DFS
    visited = np.zeros(n_atoms, dtype=bool)
    ligands = []
    
    for start_atom in range(1, n_atoms):  # Skip central atom
        if visited[start_atom]:
            continue
            
        # DFS to find connected component
        component = []
        stack = [start_atom]
        
        while stack:
            atom = stack.pop()
            if visited[atom]:
                continue
                
            visited[atom] = True
            component.append(atom)
            
            # Add unvisited neighbors to stack
            neighbors = np.where(modified_matrix[atom])[0]
            for neighbor in neighbors:
                if not visited[neighbor]:
                    stack.append(neighbor)
        
        if component:
            ligands.append(component)
    
    return ligands


def _compute_normalized_coordinates(
    coordinates: np.ndarray, 
    ligands: List[List[int]]
) -> np.ndarray:
    """
    Compute normalized coordinates efficiently.
    
    Args:
        coordinates: Raw coordinates
        ligands: Ligand groups
        
    Returns:
        Normalized coordinates
    """
    coordinates -= coordinates[0]
    # Compute ligand centroids vectorized
    ligand_coords = []  # Central atom at origin
    for ligand in ligands:
        centroid = np.mean(coordinates[ligand], axis=0)
        ligand_coords.append(centroid)
    
    coordinates_norm = np.vstack(ligand_coords)

    # Normalize distances
    norms = np.linalg.norm(coordinates_norm, axis=1, keepdims=True)
    coordinates_norm = coordinates_norm / norms

    coordinates_norm = np.vstack(([0.0, 0.0, 0.0], coordinates_norm))
    
    return coordinates_norm


def _get_best_order(
    mol: Molecule,
    coordinates: np.ndarray, 
    reference: dict, 
    geometry_class: str
) -> List[int]:
    """
    Get best order for coordinate matching with rotation alignment.
    Returns a permutation p such that coordinates[p[i]] corresponds to reference["coordinates"][1:][i].
    """
    n_neighbors = len(coordinates)-1

    # Early return for tiny or symmetric cases (keep your original behavior)
    if n_neighbors <= 2:
        return list(range(n_neighbors+1))
    #if geometry_class in ["trigonal_planar","tetrahedral"]:
    #    return list(range(n_neighbors+1))

    # Reference coords (skip index 0 as in your original code)
    reference_coords = np.asarray(reference["coordinates"], dtype=float)
    if reference_coords.shape != coordinates.shape:
        return list(range(n_neighbors+1))

    best_order = [0]+list(range(1, n_neighbors+1))
    best_rmsd = float('inf')
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")  # capture all warnings

        # Brute-force all permutations (n ≤ 6 → ≤ 720 perms, trivial)
        for perm in permutations(range(1, n_neighbors+1)):
            perm = [0]+list(perm)
            
            _, rmsd = Rotation.align_vectors(coordinates[perm], reference_coords)
            
            if rmsd < best_rmsd:
                best_rmsd = rmsd
                best_order = perm
       
    return best_order


def _generate_angle_constraints(
    central_atom: int,
    global_ligands: List[List[int]],
    reference: Dict
) -> List[Dict]:
    """
    Generate angle constraints efficiently.
    
    Args:
        atoms: Local atom indices
        ligands: Ligand groups
        best_order: Best ordering for matching
        reference: Reference geometry data
        
    Returns:
        List of angle constraints
    """

    angle_constraints = []
    
    # Check if reference is None, doesn't have angles key, or angles is None
    if reference is None or "angles" not in reference or reference["angles"] is None:
        return angle_constraints
    
    for angle_def in reference["angles"]:        
        try:
            ligand_1 = global_ligands[angle_def["nodes"][0]-1]
            ligand_2 = global_ligands[angle_def["nodes"][2]-1]
            # Create constraints for each atom in each ligand
            for atom_1 in ligand_1:
                for atom_2 in ligand_2:
                    if atom_1 != atom_2:  # Don't create constraint with same atom
                        angle_constraints.append({
                            "nodes": np.array([atom_1, central_atom, atom_2]),
                            "angle": angle_def["angle"] * np.pi / 180.0,
                        })
                            
        except (IndexError, KeyError, ValueError):
            continue  # Skip malformed angle definitions
    return angle_constraints

def _generate_dihedral_constraints(
    central_atom: int,
    global_ligands: List[List[int]],
    reference: Dict
) -> List[Dict]:
    """
    Generate dihedral constraints efficiently.
    Args:
        central_atom: Index of the central atom
        global_ligands: List of ligand atom index lists
        reference: Reference geometry data
    Returns:
        List of dihedral constraints
    """

    dihedral_constraints = []
    
    for dihedral_def in reference["dihedrals"]:        
        try:
            ligand_1 = global_ligands[dihedral_def["nodes"][0]-1]
            ligand_2 = global_ligands[dihedral_def["nodes"][2]-1]
            ligand_3 = global_ligands[dihedral_def["nodes"][3]-1]
            # Create constraints for each atom in each ligand
            for atom_1 in ligand_1:
                for atom_2 in ligand_2:
                    for atom_3 in ligand_3:
                        if atom_1 != atom_2 and atom_1 != atom_3 and atom_2 != atom_3:  # Don't create constraint with same atom
                            dihedral_constraints.append({
                                "nodes": np.array([atom_1, central_atom, atom_2, atom_3]),
                                "dihedral": dihedral_def["dihedral"] * np.pi / 180.0,
                            })      
        except (IndexError, KeyError, ValueError):
            continue  # Skip malformed angle definitions
    return dihedral_constraints
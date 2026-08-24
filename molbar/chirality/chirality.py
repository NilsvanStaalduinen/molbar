"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import Dict, List, Any
from molbar.chirality.chirality_index import get_chirality_index
from molbar.barcodes.diagonalization import _calculate_barcode
from scipy.stats import rankdata
from molbar.utils.logger import logger


def _determine_absolute_configuration(mol) -> None:
    """
    Efficiently calculate absolute configuration indices accounting for pseudochirality.
    
    This optimized version reduces redundant calculations by:
    1. Pre-computing all fragment data once
    2. Batch processing atomic number updates
    3. Only recalculating when pseudochirality effects are present
    
    Args:
        mol: Molecule object with fragments data and required attributes:
             - atomic_numbers, fragments, priorities, n_atoms, 
               unified_coulomb_matrix, cn
    
    Side Effects:
        - Sets mol.determined_chirality = True
        - Updates fragment["G0"] values in mol.fragments
        - Sets mol.analyzed_absolute_configuration = True
    """
    mol.determined_chirality = True
    atomic_numbers = mol.atomic_numbers.copy().astype(np.float32)
    
    # Pre-compute all fragment absolute configuration data
    fragment_absconf_data = {}
    has_chiral_fragments = False
    
    for fragment_id, fragment_data in mol.fragments.items():
        coordinates = fragment_data["coordinates"]
        atoms = fragment_data["atoms"]
        priorities = fragment_data["priorities"]
        core_indices = fragment_data["core_indices"]
        eta_ligands = fragment_data.get("eta_ligands", [])
        # If fragment was not optimized (e.g., trivial fragment), set G0 to 0 directly
        if fragment_data.get("trivial", False):
            G0 = 0
        else:
            G0 = get_chirality_index(coordinates, priorities, core_indices, eta_ligands, fragment_id)

        # Store pre-computed data for potential reuse
        fragment_absconf_data[fragment_id] = {
            'atoms': atoms,
            'coordinates': coordinates,
            'priorities': priorities,
            'core_indices': core_indices,
            'eta_ligands': eta_ligands,
            'G0': G0,
            'trivial': fragment_data.get("trivial", False)
        }
        fragment_data["G0"] = G0
        
        # Apply atomic number shifts for chiral fragments
        if G0 != 0:
            has_chiral_fragments = True
            shift = 0.49 if G0 == 1 else -0.49
            atomic_numbers[atoms] += shift
    
    # Only recalculate if there are chiral fragments (pseudochirality possible)
    if has_chiral_fragments:
        # Recalculate priorities based on updated atomic environment
        updated_priorities = _recalculate_priorities(
            mol, atomic_numbers
        )
        
        # Check if priorities actually changed (avoid unnecessary recalculations)
        priorities_changed = not np.array_equal(mol.priorities, updated_priorities)
        
        if priorities_changed:
            # Recalculate G0 only for fragments with changed priorities
            _update_fragment_configurations(
                mol, fragment_absconf_data, updated_priorities
            )
    
    mol.analyzed_absolute_configuration = True


def _recalculate_priorities(mol, atomic_numbers: np.ndarray) -> np.ndarray:
    """
    Recalculate atomic priorities based on updated atomic environment.
    
    Args:
        mol: Molecule object with required attributes
        atomic_numbers: Updated atomic numbers array
        
    Returns:
        Updated priorities array
    """
    eps, C = _calculate_barcode(
        mol.n_atoms, 
        mol.unified_coulomb_matrix, 
        atomic_numbers, 
        mol.cn, 
        return_eigenvec=True
    )
    
    occ_vec = np.where(eps > 1e-3, 2, 0)
    P = C @ np.diag(occ_vec) @ C.T
    densities = np.diag(P)
    rounded_normed_densities = np.round(densities, 8)
    
    return rankdata(rounded_normed_densities, method="min")


def _update_fragment_configurations(
    mol, 
    fragment_absconf_data: Dict[Any, Dict[str, Any]], 
    updated_priorities: np.ndarray
) -> None:
    """
    Update fragment configurations for fragments with changed priorities.
    
    Args:
        mol: Molecule object
        fragment_absconf_data: Pre-computed fragment data
        updated_priorities: New priority values
    """
    logger.debug("Checking for pseudochirality effects and updating fragment configurations if needed.")
    for fragment_id, fragment_data in mol.fragments.items():
        if fragment_absconf_data[fragment_id]['G0'] == 0 and not fragment_absconf_data[fragment_id].get('trivial', False):
            atoms = fragment_absconf_data[fragment_id]['atoms']
            fragment_priorities = updated_priorities[atoms]
            
            # Check if this fragment's priorities changed
            old_priorities = mol.priorities[atoms]
            if not np.array_equal(old_priorities, fragment_priorities):
                # Create new AbsoluteConfIndex with updated priorities
                coordinates = fragment_absconf_data[fragment_id]['coordinates']
                priorities = fragment_absconf_data[fragment_id]['priorities']
                core_indices = fragment_absconf_data[fragment_id]["core_indices"]
                eta_ligands = fragment_absconf_data[fragment_id].get("eta_ligands", [])
                G0 = get_chirality_index(coordinates, priorities, core_indices, eta_ligands, fragment_id)
                fragment_data["G0"] = G0


def _get_fragment_priorities(mol) -> np.ndarray:
    """
    Efficiently calculate fragment priorities using vectorized operations.
    Handles ties by assigning the same priority to fragments with identical priority patterns.
    
    Args:
        mol: Molecule object with fragments and priorities attributes
        
    Returns:
        Array of fragment priorities (1-indexed) with proper tie handling
    """
    if not hasattr(mol, 'fragments') or not mol.fragments:
        return np.array([], dtype=int)
    
    priorities = mol.priorities.copy()
    
    # Pre-allocate arrays for better performance
    n_fragments = len(mol.fragments)
    fragment_atoms_list = [fragment["atoms"] for fragment in mol.fragments.values()]
    
    # Get priorities for each fragment
    priorities_in_fragments = [priorities[atoms] for atoms in fragment_atoms_list]
    
    # Find maximum fragment size once
    max_atoms = max(len(priorities) for priorities in priorities_in_fragments)
    
    # Vectorized padding and sorting
    padded_priorities = np.zeros((n_fragments, max_atoms))
    for i, priorities_frag in enumerate(priorities_in_fragments):
        # Sort in descending order and pad with zeros
        sorted_priorities = np.sort(priorities_frag)[::-1]
        padded_priorities[i, :len(sorted_priorities)] = sorted_priorities
    
    # Lexicographic sorting using numpy
    indices = np.lexsort(padded_priorities.T[::-1])
    
    # Assign priorities with proper tie handling
    fragment_priorities = np.zeros(n_fragments, dtype=int)
    
    if n_fragments > 0:
        # Get the sorted priority patterns
        sorted_patterns = padded_priorities[indices]
        
        # Assign priorities accounting for ties
        current_priority = 1
        for i in range(n_fragments):
            fragment_priorities[indices[i]] = current_priority
            
            # Check if the next fragment (if exists) has a different pattern
            if i < n_fragments - 1:
                current_pattern = sorted_patterns[i]
                next_pattern = sorted_patterns[i + 1]
                
                # If patterns are different, increment priority for next fragment
                if not np.array_equal(current_pattern, next_pattern):
                    current_priority = i + 2  # Skip to next available priority
                # If patterns are the same, keep current_priority for next iteration

    return fragment_priorities


def _get_fragment_connectivity_matrix(mol) -> np.ndarray:
    """
    Efficiently build fragment connectivity matrix using set operations.
    
    Args:
        mol: Molecule object with fragments attribute
        
    Returns:
        Adjacency matrix representing fragment connectivity (boolean array)
    """
    if not hasattr(mol, 'fragments') or not mol.fragments:
        return np.array([])
    
    n_fragments = len(mol.fragments)
    cn_matrix = np.zeros((n_fragments, n_fragments), dtype=bool)

    # Pre-compute the full atom set and the core-atom set for every fragment.
    fragment_atom_sets = [set(fragment["atoms"]) for fragment in mol.fragments.values()]
    core_atom_sets = [
        set(np.asarray(fragment["atoms"])[fragment["core_indices"]])
        for fragment in mol.fragments.values()
    ]
    for i in range(n_fragments):
        for j in range(i + 1, n_fragments):
            if core_atom_sets[i].intersection(fragment_atom_sets[j]) or \
               core_atom_sets[j].intersection(fragment_atom_sets[i]):
                cn_matrix[i, j] = True
                cn_matrix[j, i] = True
    return cn_matrix


def _get_fragment_distance_matrix(adjacency_matrix: np.ndarray) -> np.ndarray:
    """
    Efficiently compute fragment distance matrix using Floyd-Warshall algorithm.
    
    Args:
        adjacency_matrix: Boolean adjacency matrix representing fragment connectivity
        
    Returns:
        Distance matrix with inverse distances (1/distance)
    """
    if adjacency_matrix.size == 0:
        return np.array([])
    
    n_nodes = adjacency_matrix.shape[0]
    
    # Initialize distance matrix
    # Start with infinity for all pairs, 0 for diagonal
    dist_matrix = np.full((n_nodes, n_nodes), np.inf, dtype=float)
    np.fill_diagonal(dist_matrix, 0)

    # Set distance 1 for directly connected nodes
    dist_matrix[adjacency_matrix] = 1

    # Floyd-Warshall algorithm for shortest paths
    for k in range(n_nodes):
        # Vectorized update using broadcasting
        dist_matrix = np.minimum(dist_matrix, 
                                dist_matrix[:, k:k+1] + dist_matrix[k:k+1, :])
    np.fill_diagonal(dist_matrix, 1.0)  # Diagonal should be 1
    # Convert to inverse distance matrix
    # 1/distance for finite distances, 0 for infinite distances, 1 for diagonal
    inv_dist_matrix = np.where(np.isfinite(dist_matrix) & (dist_matrix > 0), 
                              1.0 / dist_matrix, 
                              0.0)

    np.fill_diagonal(inv_dist_matrix, 1.0)  # Diagonal should be 1
    
    return inv_dist_matrix


def _get_chirality_barcode(mol) -> None:
    """
    Calculate and store the chirality barcode spectrum for the molecule.
    
    Args:
        mol: Molecule object with fragments attribute
        
    Side Effects:
        Sets mol.chirality_spectrum to the calculated spectrum
    """
    connectivity_matrix = _get_fragment_connectivity_matrix(mol)
    g0s = [fragment["G0"] for fragment in mol.fragments.values()]
    priorities = _get_fragment_priorities(mol)

    dab = _get_fragment_distance_matrix(connectivity_matrix)

    mol.chirality_spectrum = _calculate_absconf_barcode(
        len(mol.fragments), dab, g0s, priorities
    )


def _calculate_absconf_barcode(
    n_fragments: int, 
    matrix: np.ndarray, 
    abs_conf_indices: List[int], 
    priorities: np.ndarray
) -> np.ndarray:
    """
    Efficiently calculate absolute configuration barcode using vectorized operations.
    
    Args:
        n_fragments: Number of fragments
        matrix: Distance matrix between fragments
        abs_conf_indices: List of absolute configuration indices (G0 values)
        priorities: Fragment priorities array
        
    Returns:
        Eigenvalue spectrum scaled by 10
    """
    if n_fragments == 0:
        return np.array([])
    
    # Input validation
    if len(abs_conf_indices) != n_fragments:
        raise ValueError(f"abs_conf_indices length {len(abs_conf_indices)} doesn't match n_fragments {n_fragments}")
    if len(priorities) != n_fragments:
        raise ValueError(f"priorities length {len(priorities)} doesn't match n_fragments {n_fragments}")
    if matrix.shape != (n_fragments, n_fragments):
        raise ValueError(f"matrix shape {matrix.shape} doesn't match n_fragments {n_fragments}")
    
    # Vectorized diagonal computation
    matrix_diagonal = np.array(abs_conf_indices) * np.array(priorities)
    
    # Create atomic matrix using broadcasting
    atomic_matrix = np.broadcast_to(matrix_diagonal, (n_fragments, n_fragments)).copy()
    
    # Symmetrize matrix efficiently
    atomic_matrix = 0.5 * (atomic_matrix + atomic_matrix.T)
    
    # Set diagonal
    np.fill_diagonal(atomic_matrix, matrix_diagonal)
    
    # Element-wise multiplication and eigenvalue computation
    barcode_matrix = matrix * atomic_matrix
    spectrum = np.linalg.eigvalsh(barcode_matrix) * 10
    
    return spectrum
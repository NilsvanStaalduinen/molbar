"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

from typing import Dict, Tuple
import numpy as np
from molbar.data.config import config
from molbar.molecule.molecule import Molecule
from molbar.utils.logger import logger

# Mapping of atomic numbers to pseudo groups for feature encoding
PSEUDO_GROUPS: Dict[int, int] = {
    5: 0,   # Boron
    6: 1,   # Carbon  
    7: 2,   # Nitrogen
    8: 3,   # Oxygen
    14: 4,  # Silicon
    15: 5,  # Phosphorus
    16: 6   # Sulfur
    # Unknown elements map to group 9 (default)
}

def _analyze_rigid_bonds(mol: Molecule) -> None:
    """
    Analyze rigid bonds in a molecule and update its rigidity matrix.

    This function identifies rigid bonds by using a pre-trained machine learning model
    to predict bond orders. Bonds with elevated bond orders are considered rigid and
    contribute to the molecule's overall rigidity.

    Args:
        mol: Molecule object containing connectivity matrix and atomic numbers.
             Must have the following attributes:
             - cn_matrix: Connectivity matrix (n_atoms x n_atoms)
             - atomic_numbers: Array of atomic numbers
             - rigidity_matrix: Matrix to be updated with rigid bond information

    Returns:
        None: The function modifies the molecule object in-place by updating:
        - bo_matrix: Bond order matrix
        - rigidity_matrix: Updated with rigid bond contributions
        - analyzed_rigid_bonds: Flag indicating analysis completion

    Raises:
        ValueError: If molecule lacks required attributes or has invalid dimensions
        AttributeError: If config model is not properly initialized
    """
    # Validate input molecule
    if not hasattr(mol, 'cn_matrix') or mol.cn_matrix is None:
        raise ValueError("Molecule must have a connectivity matrix (cn_matrix)")
    
    if not hasattr(mol, 'atomic_numbers') or mol.atomic_numbers is None:
        raise ValueError("Molecule must have atomic numbers")
    
    if mol.cn_matrix.shape[0] != len(mol.atomic_numbers):
        raise ValueError("Connectivity matrix dimensions must match number of atoms")
    
    # Extract bonds from upper triangular part of connectivity matrix
    bonds = np.vstack(np.where(np.triu(mol.cn_matrix)))
    
    if bonds.shape[1] == 0:
        # No bonds found - initialize empty matrices and return
        mol.bo_matrix = mol.cn_matrix.copy()
        mol.analyzed_rigid_bonds = True
        return

    # Calculate coordination numbers
    coordination_numbers = np.round(mol.cn_matrix.sum(axis=1)).astype(np.int32)

    #Update thr from input
    config.electronic_model.thr = mol.electronic_thrs
    
    # Generate features for bond order prediction
    try:
        node_features, edge_features, mask = get_features(
            mol.coordinates,
            mol.atomic_numbers, 
            coordination_numbers,
            bonds, 
            np.array(config.config_data["electronegativity"]["values"])
        )
    except KeyError as e:
        raise AttributeError(f"Config missing required data: {e}")

    # Predict bond orders using the pre-trained model
    try:
        elevated_wbos, probs = config.electronic_model.predict(node_features, bonds, edge_features)
    except AttributeError:
        raise AttributeError("Config model not properly initialized")
    
    # Apply mask to filter out invalid predictions (element-wise)
    elevated_wbos = elevated_wbos * mask
    #for i, bond, prob in zip(range(bonds.shape[1]), bonds.T, probs):
        #Predicted WBO = {elevated_wbos[i]:.3f}, Probability = {prob:.3f},
        #print(f"Bond {bond[0]}-{bond[1]}  Planarity Feature = {edge_features[i, 1]:.3f}")
    # Apply electronic bond hindrance constraints efficiently
    if mol.constraints:
        bond_constraints = mol.constraints.get("bond_hindrance", None)
        if bond_constraints:
            # Collect all electronic constraint atom pairs
            electronic_pairs = []
            for bond_constraint in bond_constraints:
                if bond_constraint["type"] == "electronic":
                    atoms = bond_constraint["atoms"]
                    # Add both directions for undirected bonds
                    electronic_pairs.extend([(atoms[0], atoms[1]), (atoms[1], atoms[0])])
            
            if electronic_pairs:
                # Convert to numpy array for vectorized operations
                electronic_pairs = np.array(electronic_pairs, dtype=np.int32)
                
                # Create bond pairs from bonds array for comparison
                bond_pairs = bonds.T  # Shape: (n_bonds, 2)
               
                
                # Use broadcasting to find matches efficiently
                # Shape: (n_bonds, 1, 2) == (1, n_constraints, 2) -> (n_bonds, n_constraints, 2)
                matches = (bond_pairs[:, None, :] == electronic_pairs[None, :, :]).all(axis=2)
                
                # Find bonds that match any electronic constraint
                constrained_bonds = matches.any(axis=1)
                if not np.any(constrained_bonds):
                    logger.warning("No electronic constraints matched any bonds. Check input constraints.")
                # Set bond orders to 1.0 for electronically constrained bonds
                elevated_wbos[constrained_bonds] = 1.0

    # Create symmetric rigidity matrix from predicted bond orders
    i, j = bonds

    rigid_bonds = np.zeros_like(mol.cn_matrix)
    rigid_bonds[i, j] = elevated_wbos
    rigid_bonds[j, i] = elevated_wbos
    # Update molecule properties
    mol.electronic_bonds = bonds[:, elevated_wbos == 1.0].T.tolist()  # Store indices of electronically rigid bonds
    mol.electronic_bond_probabilities = probs[elevated_wbos == 1.0].tolist()  # Store probabilities of electronically rigid bonds
    mol.bo_matrix = mol.cn_matrix + rigid_bonds
    mol.rigidity_matrix += rigid_bonds
    mol.analyzed_rigid_bonds = True

def calculate_flattening_degree(coords, edge_index, src_idx, dst_idx, degree, src_elem, dst_elem) -> float:
    """
    Calculate flattening degree for an edge based on dihedral angles.
    
    Returns a value from 0 to 1:
    - 1: perfectly flat (dihedrals near 0° or 180°)
    - 0: not flat (dihedrals near 90°) or degree > 3
    
    Args:
        coords: Atomic coordinates (n_atoms, 3)
        edge_index: Edge connectivity (2, n_edges)
        src_idx: Source atom index
        dst_idx: Destination atom index
        degree: Degree of each atom
        src_elem: Atomic number of source atom
        dst_elem: Atomic number of destination atom
    """
    src_degree = degree[src_idx].item()
    dst_degree = degree[dst_idx].item()
    
    
    if src_degree > 3 or dst_degree > 3 or src_degree <= 1 or dst_degree <= 1:
        return 0.0 # Return 0 if either atom has degree > 3 or degree <= 1 
                   #(to many or not enough neighbors to define planarity)
    elif (src_degree == 2 and src_elem == 6) or (dst_degree == 2 and dst_elem == 6):
        return 1.0  # C with degree 2 is always flat
    
    # Get neighbors for src and dst (excluding each other)
    src_neighbors = []
    dst_neighbors = []
    
    for i in range(edge_index.shape[1]):
        if edge_index[0, i] == src_idx and edge_index[1, i] != dst_idx:
            src_neighbors.append(edge_index[1, i].item())
        elif edge_index[1, i] == src_idx and edge_index[0, i] != dst_idx:
            src_neighbors.append(edge_index[0, i].item())
            
        if edge_index[0, i] == dst_idx and edge_index[1, i] != src_idx:
            dst_neighbors.append(edge_index[1, i].item())
        elif edge_index[1, i] == dst_idx and edge_index[0, i] != src_idx:
            dst_neighbors.append(edge_index[0, i].item())
    
    if len(src_neighbors) == 0 or len(dst_neighbors) == 0:
        return 1.0
    
    # Calculate dihedral angles for all combinations
    src_pos = coords[src_idx]
    dst_pos = coords[dst_idx]
    
    for n_src in src_neighbors:
        for n_dst in dst_neighbors:
            # Calculate dihedral angle for n_src - src - dst - n_dst
            p1 = coords[n_src]
            p2 = src_pos
            p3 = dst_pos
            p4 = coords[n_dst]
            
            # Vectors
            b1 = p2 - p1
            b2 = p3 - p2
            b3 = p4 - p3
            
            # Normal vectors
            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)
            
            # Normalize
            n1_norm = np.linalg.norm(n1)
            n2_norm = np.linalg.norm(n2)
            
            if n1_norm < 1e-6 or n2_norm < 1e-6:
                continue  # Skip degenerate cases
            
            n1 = n1 / n1_norm
            n2 = n2 / n2_norm
            
            # Calculate angle between normals
            cos_angle = np.clip(np.dot(n1, n2), -1.0, 1.0)
            angle = np.arccos(cos_angle)  # in radians
            
            # Check deviation from planarity (0° or 180° is flat)
            # Deviation is the minimum of angle and (π - angle)
            deviation = min(angle, np.pi - angle)
            if (src_elem == 6 and dst_elem in [7, 8]) or (dst_elem == 6 and src_elem in [7, 8]):
                # If any dihedral deviates more than 45° from being flat, return 0
                if deviation > np.pi / 4:  # 45° in radians
                    return 0.0
            else:
                # For other bonds, allow up to 45° deviation
                if deviation > np.pi / 4:  # 45° in radians
                    return 0.0
    # If we get here, all dihedrals are within 45° of being flat
    return 1.0

def get_features(
    coordinates: np.ndarray,
    atomic_numbers: np.ndarray, 
    degree: np.ndarray, 
    edges: np.ndarray, 
    electronegativity: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate node and edge features for bond order prediction.

    This function computes molecular features required for the machine learning model
    to predict bond orders. It creates one-hot encoded features for atomic numbers
    and coordination numbers, plus electronegativity-based edge features.

    Args:
        atomic_numbers: Array of atomic numbers for each atom (shape: n_atoms)
        coordination_numbers: Array of coordination numbers for each atom (shape: n_atoms)  
        edges: Array of bond indices, shape (2, n_bonds) where edges[0] and edges[1]
               contain atom indices for each bond
        electronegativity: Array of electronegativity values indexed by atomic number

    Returns:
        Tuple containing:
        - node_features: One-hot encoded node features (shape: n_atoms, 30)
                        [atomic_group_one_hot(10) + coordination_one_hot(20)]
        - edge_features: Edge features based on electronegativity difference (shape: n_bonds, 1)
        - mask: Integer mask for valid bonds (1=valid, 0=invalid) (shape: n_bonds)

    Note:
        - Coordination numbers are clipped to range [0, 19] for one-hot encoding
        - Unknown atomic numbers are mapped to pseudo group 9 and masked out
        - Edge features contain electronegativity difference between bonded atoms
    """
    n_atoms = len(atomic_numbers)
    coordination_numbers = np.zeros((n_atoms, 20), dtype=np.float32)
    degree = np.clip(degree, 0, 19)
    coordination_numbers[np.arange(n_atoms), degree] = 1.0

    # Node features
    zeta = np.array([PSEUDO_GROUPS.get(z.item(), 9) for z in atomic_numbers], dtype=np.int64)
    atomic_numbers_hot = np.zeros((n_atoms, 10), dtype=np.float32)
    atomic_numbers_hot[np.arange(n_atoms), zeta] = 1.0

    en = np.array(electronegativity[atomic_numbers - 1], dtype=np.float32)
    node_feature = np.concatenate([
        atomic_numbers_hot, 
        coordination_numbers
    ], axis=-1).astype(np.float32)

    # Edge features
    edge_features = np.zeros((edges.shape[1], 1), dtype=np.float32)
    mask = np.ones(edges.shape[1], dtype=np.float32)
    for i in range(edges.shape[1]):
        src, dst = edges[:, i]
        group_src = atomic_numbers_hot[src].argmax().item()
        group_dst = atomic_numbers_hot[dst].argmax().item()
        # Calculate flattened degree of edge nodes
        src_elem = atomic_numbers[src]
        dst_elem = atomic_numbers[dst]
        flat_degree = calculate_flattening_degree(coordinates, edges, src, dst, degree, src_elem, dst_elem)
        if (group_src == 9) or (group_dst == 9) or (flat_degree == 0):
            mask[i] = 0 # Mask out edges with unknown atomic numbers
        edge_features[i, 0] = np.abs(en[src] - en[dst])
        #edge_features[i, 1] = flat_degree
    return node_feature, edge_features, mask

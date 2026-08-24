"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import List, Set
from molbar.molecule.molecule import Molecule
from molbar.barcodes.diagonalization import _calculate_barcode
from molbar.topology.wbo import _analyze_rigid_bonds
from molbar.data.config import config

def _find_connected_components(adjacency_matrix: np.ndarray) -> List[Set[int]]:
    """
    Find connected components in a graph represented by an adjacency matrix.
    
    Uses depth-first search to identify connected components without NetworkX dependency.
    
    Args:
        adjacency_matrix: Binary adjacency matrix where 1 indicates an edge
        
    Returns:
        List of sets, where each set contains the indices of nodes in a connected component
    """
    n_nodes = adjacency_matrix.shape[0]
    if n_nodes == 0:
        return []
    
    visited = np.zeros(n_nodes, dtype=bool)
    components = []
    
    def dfs(node: int, component: Set[int]) -> None:
        """Depth-first search to find all nodes in current component."""
        visited[node] = True
        component.add(node)
        
        # Find neighbors using numpy operations
        neighbors = np.where(adjacency_matrix[node] > 0)[0]
        for neighbor in neighbors:
            if not visited[neighbor]:
                dfs(neighbor, component)
    
    for node in range(n_nodes):
        if not visited[node]:
            component = set()
            dfs(node, component)
            components.append(component)
    
    return components

def _define_bonds(mol: Molecule):
    """
    Defines the bond connectivity in the molecule by calculating atom coordination and identifying eta bonds.
    
    This function internally calls `_define_coordination` to calculate coordination numbers (CN) for all atoms in 
    the molecule and `_find_eta_bonds` to identify eta bonds for metal atoms.
    
    Args:
        mol (Molecule): An instance of the Molecule class containing atomic and bonding data.

    Returns:
        None: Modifies the molecule object in-place by setting its coordination matrix and eta bonds.
    """
    _define_coordination(mol)
    _find_eta_bonds(mol)
    _analyze_rigid_bonds(mol)

def _define_bonds_from_constraints(mol: Molecule):
    """
    Defines the bond connectivity in the molecule using custom Wiberg Bond Order (WBO) values provided in constraints.

    This function sets the coordination matrix based on the custom WBO values and then analyzes rigid bonds.

    Args:
        mol (Molecule): An instance of the Molecule class containing atomic and bonding data.

    Returns:
        None: Modifies the molecule object in-place by setting its coordination matrix based on custom WBO values.
    """
    custom_wbo = mol.constraints.get("custom_wbo", None)
    if custom_wbo is None:
        raise ValueError("Custom WBO values not found in molecule constraints.")
    
    # Thresholding already happened for bonds read from an xtb wbo file, which
    # also carries its own electronic threshold. YAML input keeps the original
    # default so existing constraint files behave unchanged.
    electronic_thrs = custom_wbo.get("electronic_thrs", 1.24)

    mol.cn_matrix = np.zeros((mol.n_atoms, mol.n_atoms), dtype=int)
    rigid_bonds = np.zeros((mol.n_atoms, mol.n_atoms), dtype=int)
    for bond, order in zip(custom_wbo["bonds"], custom_wbo["wbo"]):
        mol.cn_matrix[bond[0], bond[1]] = 1
        mol.cn_matrix[bond[1], bond[0]] = 1
        if order >= electronic_thrs:
            rigid_bonds[bond[0], bond[1]] = 1
            rigid_bonds[bond[1], bond[0]] = 1
    mol.bo_matrix = mol.cn_matrix + rigid_bonds
    mol.rigidity_matrix += rigid_bonds
    
    mol.neighbors = [np.where(mol.cn_matrix[i] > 0)[0] for i in range(mol.cn_matrix.shape[0])]
    mol.analyzed_rigid_bonds = True
    mol.cn = mol.cn_matrix.sum(axis=1)

def _get_topology_barcode(mol: Molecule):
    """
    Calculates the topology barcode of the molecule based on its coordination matrix and atomic properties.

    The function first calculates the eigenvalue spectrum (barcode) for all atoms in the molecule, followed by a 
    calculation for heavy atoms (non-hydrogen) only.

    This optimized version reduces array allocations and improves indexing efficiency.

    Args:
        mol (Molecule): An instance of the Molecule class, containing the atom count, coordination matrix, atomic 
        numbers, and other necessary atomic properties.

    Returns:
        None: The molecule object is updated in-place with the calculated topology spectrum and heavy atom 
        topology spectrum.
    """
    # Calculate full topology spectrum
    mol.topology_spectrum, mol.topology_orbitals = _calculate_barcode(
        mol.n_atoms, mol.cn_matrix, mol.atomic_numbers, mol.cn, return_eigenvec=True
    )
    
    # More efficient heavy atom calculation
    heavy_mask = mol.elements != "H"
    heavy_indices = np.where(heavy_mask)[0]
    n_heavy_atoms = len(heavy_indices)
    
    if n_heavy_atoms > 0:
        # Direct indexing is more efficient than np.ix_ for this case
        heavy_cn_matrix = mol.cn_matrix[heavy_mask][:, heavy_mask]
        heavy_atomic_numbers = mol.atomic_numbers[heavy_indices]
        heavy_cn = heavy_cn_matrix.sum(axis=1)
        
        mol.heavy_topology_spectrum, _ = _calculate_barcode(
            n_heavy_atoms, heavy_cn_matrix, heavy_atomic_numbers, heavy_cn, return_eigenvec=False
        )
    else:
        # Handle edge case where there are no heavy atoms
        mol.heavy_topology_spectrum = np.array([])


def _define_coordination(mol: Molecule) -> None:
    """
    Determines the coordination (bonds) between atoms in a molecule by comparing interatomic distances
    to reference covalent radii, scaled by a factor. This method is adapted from the approach described in:

        Stefan Grimme, Jens Antony, Stephan Ehrlich, and Helge Krieg
        J. Chem. Phys. 132, 154104 (2010); DOI:10.1063/1.3382344

    For metal atoms, a scaling factor of 1.15 is used (instead of 1.3 as in the original publication)
    to improve accuracy for organometallic complexes.

    Covalent radii are sourced from:
        Pyykkö, Pekka, and Michiko Atsumi
        Chem. Eur. J. 15.1, 186-197 (2009); DOI:10.1002/chem.200800987

    Args:
        mol (Molecule): A molecule object containing atom coordinates, atomic numbers, covalent radii,
                        and other relevant properties.

    Returns:
        None: The molecule object is modified in-place, with the coordination matrix and related
              properties updated to reflect the detected bonds.
    """
    n_atoms = len(mol.atomic_numbers)
    coordinates = mol.coordinates
    atomic_numbers = mol.atomic_numbers
    
    # Initialize adjacency matrix
    adjacency_matrix = np.zeros((n_atoms, n_atoms), dtype=int)
    
    # Extract parameters
    rcov = config.config_data["covalent_radii"]["values"]

    rij = np.linalg.norm(coordinates[:, np.newaxis, :] - coordinates[np.newaxis, :, :], axis=-1)
    # Calculate adjacency matrix
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            # Get atomic properties
            at_i = atomic_numbers[i] - 1  # Convert to 0-based indexing
            at_j = atomic_numbers[j] - 1
            fi = 1.15 if mol.is_metal[i] else 4./3.
            fj = 1.15 if mol.is_metal[j] else 4./3.
            ri0 = fi*rcov[at_i]
            rj0 = fj*rcov[at_j]
            if rij[i, j] < (ri0 + rj0):  # Bond threshold check
                adjacency_matrix[i, j] = 1
                adjacency_matrix[j, i] = 1
    
    # Set molecule properties
    mol.cn_matrix = adjacency_matrix.astype(float)
    mol.cn = mol.cn_matrix.sum(axis=1)
    mol.neighbors = [np.where(adjacency_matrix[i])[0] for i in range(adjacency_matrix.shape[0])]


def _find_eta_bonds(mol: Molecule):
    """
    Identifies eta bonds in the molecule, which are partial bonds between metal atoms and ligands.

    For each metal atom in the molecule, the function identifies its neighbors, constructs a local bonding topology, 
    and adjusts the bond orders to reflect eta bonding. Eta bonds are set to 0.5 in the coordination matrix.

    This optimized version reduces array allocations and improves graph processing efficiency.

    Args:
        mol (Molecule): An instance of the Molecule class, containing metal atoms and their connectivity.

    Returns:
        None: The molecule's coordination matrix is updated to reflect eta bonds.
    """
    if len(mol.metal_atoms) == 0:
        return  # Early return if no metal atoms
    
    # Pre-allocate arrays to avoid repeated allocations
    for metal_atom in mol.metal_atoms:
        # Get neighbors directly using boolean indexing (more efficient)
        neighbors_mask = mol.cn_matrix[metal_atom] == 1
        neighbors = np.where(neighbors_mask)[0]
        
        if len(neighbors) == 0:
            continue  # Skip if no neighbors
        
        # Extract local topology using advanced indexing
        local_topology = mol.cn_matrix[np.ix_(neighbors, neighbors)]
        
        # Only create graph if there are bonds in local topology
        if np.any(local_topology):
            # Find connected components using custom implementation
            components = _find_connected_components(local_topology)
            
            # Process connected components more efficiently
            for ligand_indices in components:
                if len(ligand_indices) > 1:
                    # Convert to array once
                    ligand_array = np.array(list(ligand_indices))
                    actual_ligand_indices = neighbors[ligand_array]
                    
                    # Update both directions simultaneously using advanced indexing
                    mol.cn_matrix[metal_atom, actual_ligand_indices] = 0.5
                    mol.cn_matrix[actual_ligand_indices, metal_atom] = 0.5
                

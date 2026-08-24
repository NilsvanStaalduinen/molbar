"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

from typing import Any, Tuple
import os
import warnings
import shutil
import numpy as np

from molbar.utils.debug import _get_debug_path
from molbar.utils.molbaropt import MolBarOpt
from molbar.barcodes.diagonalization import _calculate_barcode
from molbar.utils.logger import logger


def _find_connected_components(adjacency_matrix: np.ndarray) -> list:
    """
    Find connected components in a graph using NumPy.
    
    Args:
        adjacency_matrix: Square boolean or integer matrix representing graph connectivity.
        
    Returns:
        List of sets, each containing node indices of a connected component.
    """
    n_nodes = adjacency_matrix.shape[0]
    visited = np.zeros(n_nodes, dtype=bool)
    components = []
    
    def _dfs(node: int, component: set) -> None:
        """Depth-first search to find all nodes in a component."""
        visited[node] = True
        component.add(node)
        # Find all neighbors
        neighbors = np.where(adjacency_matrix[node] > 0)[0]
        for neighbor in neighbors:
            if not visited[neighbor]:
                _dfs(neighbor, component)
    
    for node in range(n_nodes):
        if not visited[node]:
            component = set()
            _dfs(node, component)
            components.append(component)

    return components


def _setup_debug_directory(mol: Any) -> str:
    """
    Set up debug directory for molecule trajectory writing.
    
    Args:
        mol: Molecule object with write_trj and filepath attributes.
        
    Returns:
        Debug path string if debugging enabled, None otherwise.
    """
    if not mol.write_trj:
        return None
        
    debug_path = _get_debug_path(mol.filepath)
    if os.path.exists(debug_path):
        shutil.rmtree(debug_path)
    os.makedirs(debug_path, exist_ok=True)
    return debug_path


def _get_topography_barcode(mol: Any) -> None:
    """
    Compute topography barcode for a molecule.
    
    This function analyzes molecular fragments and computes a topography spectrum
    that characterizes the molecular topology.
    
    Args:
        mol: Molecule object containing geometry and topology information.
            Must have attributes: n_atoms, atomic_numbers, cn, etc.
            
    Note:
        Results are stored in mol.topography_spectrum attribute.
    """
    if not hasattr(mol, "determined_topography"):
        _idealize_fragments(mol)
    
    mol.topography_spectrum, _ = _calculate_barcode(
        mol.n_atoms, 
        mol.unified_coulomb_matrix, 
        mol.atomic_numbers, 
        mol.cn, 
        return_eigenvec=False
    )

def _idealize_fragments(mol: Any) -> None:
    """
    Idealize molecular fragments through optimization.
    
    This function identifies molecular fragments based on the rigidity matrix,
    optimizes each fragment individually, and constructs a unified Coulomb matrix.
    
    Args:
        mol: Molecule object containing topology and geometry information.
             Must have attributes: rigidity_matrix, cn, n_atoms, bond_constraints, etc.
             
    Note:
        Results are stored in mol.unified_coulomb_matrix and mol.fragments attributes.
    """
    # Set up debug directory if needed
    debug_path = _setup_debug_directory(mol)
    mol.determined_topography = True
    
    # Create adjacency matrix from rigidity matrix
    adjacency_matrix = (mol.rigidity_matrix > 0.5).astype(int)

    # Find connected components (fragments) using NumPy-based algorithm
    all_components = _find_connected_components(adjacency_matrix)

    # Filter fragments: keep multi-atom fragments or single atoms with cn > 1
    fragments = []
    for component in all_components:
        if len(component) > 1:
            fragments.append(component)
        else:
            atom_idx = list(component)[0]
            if mol.cn[atom_idx] > 1:
                fragments.append(component)
    
    # If no qualifying fragments found, use all components
    if len(fragments) == 0:
        fragments = all_components
    
    # Initialize Coulomb matrix for all fragments
    coulomb_matrix = np.zeros((mol.n_atoms, mol.n_atoms, len(fragments)))*np.nan
    
    # Process each fragment
    for fragment_idx, fragment in enumerate(fragments):
        atoms, fragment_coulomb_matrix = _idealize_fragment(
            mol, 
            fragment, 
            fragment_idx, 
            write_trj=mol.write_trj, 
            data_path=debug_path
        )
        
        # Insert fragment Coulomb matrix into overall matrix
        ith_nodes, jth_nodes = np.meshgrid(atoms, atoms)
        coulomb_matrix[ith_nodes, jth_nodes, fragment_idx] = fragment_coulomb_matrix
    
    # Average Coulomb matrices across fragments
    count_element_in_fragments = np.count_nonzero(~np.isnan(coulomb_matrix), axis=2)
    count_element_in_fragments = np.where(count_element_in_fragments == 0, 1, count_element_in_fragments)
    
    coulomb_matrix = np.nan_to_num(coulomb_matrix, nan=0.0)
    average_cm_matrix = np.sum(coulomb_matrix, axis=2) / count_element_in_fragments
    
    # Apply bond constraints to average matrix
    for bond in mol.bond_constraints:
        atom1, atom2 = bond["nodes"]
        distance = bond["distance"]
        average_cm_matrix[atom1, atom2] = 1 / distance
        average_cm_matrix[atom2, atom1] = 1 / distance
    
    mol.unified_coulomb_matrix = average_cm_matrix

def _create_trivial_coulomb_fragment(
    mol: Any,
    atoms: np.ndarray,
    fragment_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a trivial fragment for single-atom coulomb geometry class.
    
    Args:
        mol: Molecule object containing molecular data.
        atoms: Array of atom indices in the fragment.
        fragment_id: Unique identifier for the fragment.
        
    Returns:
        Tuple of (atoms, coulomb_matrix) with zero Coulomb matrix.
    """
    fragment_data = {
        "final_energy": 0.0,
        "convergence": True,
        "atoms": atoms,
        "core_indices": [0],
        "priorities": np.array(mol.priorities[atoms].tolist()),
        "elements": mol.elements[atoms],
        "coordinates": mol.coordinates[atoms],
        "coulomb_matrix": np.zeros((len(atoms), len(atoms))),
        "eta_ligands": [],
        "trivial": True
    }
    mol.fragments[fragment_id] = fragment_data
    return atoms, np.zeros((len(atoms), len(atoms)))

def _filter_metal_atoms(
    atoms: np.ndarray,
    adjacent_atoms: np.ndarray,
    mol: Any
) -> np.ndarray:
    """
    Filter out bridging metal atoms with exactly two neighbors.
    
    Args:
        atoms: Array of atom indices in the fragment.
        adjacent_atoms: Array of adjacent atom indices.
        mol: Molecule object containing metal_atoms and cn_matrix.
        
    Returns:
        Filtered array of atom indices with bridging metals removed.
    """
    if len(adjacent_atoms) == 0 or len(mol.metal_atoms) == 0:
        return atoms
    
    # Find which adjacent atoms are metals
    metal_mask = np.isin(adjacent_atoms, mol.metal_atoms)
    metal_adjacent = adjacent_atoms[metal_mask]
    
    if len(metal_adjacent) == 0:
        return atoms
    
    # Vectorized count of metal neighbors
    metal_neighbor_counts = (mol.cn_matrix[metal_adjacent, :][:, atoms] >= 0.5).sum(axis=1)
    atoms_to_remove = metal_adjacent[metal_neighbor_counts == 2]
    
    # Single filtering operation
    if len(atoms_to_remove) > 0:
        atoms = atoms[~np.isin(atoms, atoms_to_remove)]
    
    return atoms

def _find_eta_ligands(
    local_cn_matrix: np.ndarray,
    atoms: np.ndarray,
    fragment: set
) -> Tuple[np.ndarray, list]:
    """
    Find eta atoms and terminal eta ligands in a fragment.
    
    Eta atoms have partial connectivity (0.5) and are not part of the core fragment.
    Terminal eta ligands are connected components of eta atoms.
    
    Args:
        local_cn_matrix: Local connectivity matrix for the fragment.
        atoms: Array of all atom indices in the fragment (core + adjacent).
        fragment: Set of core fragment atom indices.
        
    Returns:
        Tuple of (eta_atoms, terminal_eta_ligands) where:
            - eta_atoms: Array of eta atom indices
            - terminal_eta_ligands: List of arrays, each containing indices of a terminal eta ligand
    """
    core_indices = [idx for idx, atom in enumerate(atoms) if atom in fragment]
    
    # Find eta atoms (atoms with partial connectivity)
    eta_atoms = np.array([
        atom for atom in np.unique(np.argwhere(local_cn_matrix == 0.5).flatten()) 
        if atom not in core_indices
    ]).astype(int)
    
    # Find terminal eta ligands using NumPy-based connected components
    terminal_eta_ligands = []
    if len(eta_atoms) > 0:
        eta_cn_matrix = local_cn_matrix[np.ix_(eta_atoms, eta_atoms)]
        eta_components = _find_connected_components(eta_cn_matrix)
        terminal_eta_ligands = [eta_atoms[list(ligand)] for ligand in eta_components]
    
    return eta_atoms, terminal_eta_ligands

def _extract_fragment_constraints(
    n_atoms: int,
    mol: Any,
    fragment: set,
    terminal_eta_ligands: list,
    glob2loc: dict,
) -> Tuple[list, list, list, list, list, list, list, list]:
    """
    Extract optimization constraints for a molecular fragment.
    
    Args:
        n_atoms: Total number of atoms in the fragment (core + adjacent).
        mol: Molecule object containing constraint data.
        fragment: Set of core fragment atom indices.
        glob2loc: Global to local atom index mapping.
        
    Returns:
        Tuple of (bonds, rij0, angles, alpha0, dihedrals, theta0, repulsion_pairs, charges):
            - bonds: List of bond atom pairs in local indices
            - rij0: List of target bond distances
            - angles: List of angle atom triplets in local indices
            - alpha0: List of target angles
            - dihedrals: List of dihedral atom quartets in local indices
            - theta0: List of target dihedrals
            - repulsion_pairs: List of atom pairs for electrostatic repulsion
            - charges: List of charges for repulsion pairs
    """

    # Extract bond constraints
    rij0 = []
    bonds = []
    for bond in mol.bond_constraints:
        if len(set(bond["nodes"]).intersection(fragment)):
            try:
                bonds.append([glob2loc[atom] for atom in bond["nodes"]])
                rij0.append(bond["distance"])
            except KeyError:
                continue
    # Within all terminal eta ligands, set the bond distances to 0.0
    for ligand in terminal_eta_ligands:
        ligand_array = np.array(list(ligand))
        for i in range(len(ligand_array)):
            for j in range(i + 1, len(ligand_array)):
                bonds.append([ligand_array[i], ligand_array[j]])
                rij0.append(0.0)
    
    # Extract angle constraints
    alpha0 = []
    angles = []
    for angle in mol.angle_constraints:
        if angle["nodes"][1] in fragment:
            try:
                angles.append([glob2loc[atom] for atom in angle["nodes"]])
                alpha0.append(angle["angle"])
            except KeyError:
                continue
    
    # Extract dihedral constraints
    theta0 = []
    dihedrals = []
    for dihedral in mol.dihedral_constraints:
        if dihedral["nodes"][1] in fragment:
            try:
                dihedrals.append([glob2loc[atom] for atom in dihedral["nodes"]])
                theta0.append(dihedral["dihedral"])
            except KeyError:
                continue
    
    repulsion_pairs = []
    charges = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            in_same_ligand = False
            for ligand in terminal_eta_ligands:
                if i in ligand and j in ligand:
                    in_same_ligand = True
                    break
            if not in_same_ligand:
                repulsion_pairs.append((i, j))
                charges.append(1e2)

    return bonds, rij0, angles, alpha0, dihedrals, theta0, repulsion_pairs, charges

def _idealize_fragment(
    mol: Any, 
    fragment: set, 
    fragment_id: int = 0, 
    write_trj: bool = False, 
    data_path: str = "./debug"
) -> Tuple:
    """
    Optimize a single molecular fragment.
    
    This function takes a molecular fragment, sets up optimization constraints,
    and performs geometry optimization to idealize the fragment structure.
    
    Args:
        mol: Molecule object containing molecular data.
        fragment: Set of atom indices belonging to the fragment.
        fragment_id: Unique identifier for the fragment.
        write_trj: Whether to write trajectory files.
        data_path: Path for data files.
        
    Returns:
        Tuple of (atoms, coulomb_matrix) where:
            - atoms: Array of atom indices in the fragment
            - coulomb_matrix: Coulomb matrix for the optimized fragment
    """
    # Convert fragment set to numpy array directly
    fragment_array = np.array(list(fragment))
  
    # Get all connections for fragment
    cn_submatrix = mol.cn_matrix[fragment_array, :]
    adjacent_mask = (cn_submatrix >= 0.5).any(axis=0)
    adjacent_mask[fragment_array] = False  # Exclude fragment atoms themselves
    adjacent_atoms = np.where(adjacent_mask)[0]
    # Combine fragment and adjacent atoms
    atoms = np.sort(np.hstack((fragment_array, adjacent_atoms))).astype(int)
    
    # Handle trivial single-atom coulomb fragments
    if (len(fragment_array) == 1) and (mol.geometry_classes[fragment_array[0]] == "coulomb"):
        return _create_trivial_coulomb_fragment(mol, atoms, fragment_id)

    # Filter out bridging metal atoms, as these are not constrained and are flexible
    atoms = _filter_metal_atoms(atoms, adjacent_atoms, mol)

    # Extract local connectivity matrix and find eta ligands
    local_cn_matrix = mol.cn_matrix[np.ix_(atoms, atoms)]
    eta_atoms, terminal_eta_ligands = _find_eta_ligands(local_cn_matrix, atoms, fragment)
    core_indices = [idx for idx, atom in enumerate(atoms) if atom in fragment]
    
    # Extract molecular properties for fragment atoms
    elements = mol.elements[atoms]
    atomic_numbers = mol.atomic_numbers[atoms]
    coordinates = mol.coordinates[atoms]
    masses = mol.masses[atoms]
    # Create global-to-local index mapping
    glob2loc = {glob: loc for loc, glob in enumerate(atoms)}
    
    # Extract constraints involving fragment atoms
    bonds, rij0, angles, alpha0, dihedrals, theta0, repulsion_pairs, charges = \
        _extract_fragment_constraints(len(atoms), mol, fragment, terminal_eta_ligands, glob2loc)

    for ligand in terminal_eta_ligands:
        ligand = [int(a) for a in ligand]
        for i in range(len(ligand)):
            for j in range(i + 1, len(ligand)):
                bonds.append([ligand[i], ligand[j]])
                rij0.append(0.0)

    # Set up debug path
    if write_trj and data_path is not None:
        trj_path = os.path.join(data_path, f"{fragment_id+1}.log")
        opt_path = os.path.join(data_path, f"{fragment_id+1}.xyz")
    else:
        trj_path, opt_path = None, None

    if logger.getEffectiveLevel() <= 10:
        verbose = True
    else:
        verbose = False
    
    logger.debug("Optimizing fragment %d with %d atoms (%d core, %d eta)", 
        fragment_id+1, len(atoms), len(core_indices), len(eta_atoms)
    )
    logger.debug("  Bonds: %d, Angles: %d, Dihedrals: %d, Repulsions: %d", 
        len(bonds), len(angles), len(dihedrals), len(repulsion_pairs)
    )
    # Debug option: use scipy minimize with Newton-CG instead of MolBarOpt
    use_scipy_debug = False
    if len(atoms) > 150:
        use_scipy_debug = True
    if use_scipy_debug:
        from molbar.utils.debug_optimizer import optimize_fragment_scipy_debug
        convergence, final_energy, final_coordinates, steps, message = optimize_fragment_scipy_debug(
            bonds=bonds,
            angles=angles, 
            dihedrals=dihedrals,
            repulsion_pairs=repulsion_pairs,
            rij0=rij0,
            alpha0=alpha0,
            theta0=theta0,
            charges=charges,
            elements=elements,
            atomic_numbers=atomic_numbers,
            masses=masses,
            coordinates=coordinates,
            trajectory_file=trj_path,
            final_geometry_file=opt_path,
            verbose=verbose,
            fragment_id=fragment_id
        )
    else:
        # Use standard MolBarOpt optimizer
        optimizer = MolBarOpt(len(atoms), bonds, angles, dihedrals, repulsion_pairs,
                    rij0, alpha0, theta0, charges,
                    k_bonds=1e6, k_angles=4e3, k_dihedrals=2e3,
                    elements=elements, 
                    atomic_numbers=atomic_numbers,
                    masses=masses,
                    trust_radius=0.3,
                    e_tol=1e-2,
                    x_tol=1e-3,
                    max_steps=1000,
                    max_micro_steps=20,
                    _molopt=True
                    )
        convergence, final_energy, final_coordinates, steps, message = optimizer.optimize(coordinates, trajectory_file=trj_path, final_geometry_file=opt_path, verbose=verbose)


    if not convergence:
        logger.warning(f"Fragment {fragment_id+1} of {mol.filepath} did not converge: {message}")
    
    # Compute distance matrix for optimized coordinates
    rij = np.sqrt(np.sum(
        (final_coordinates[:, np.newaxis, :] - final_coordinates[np.newaxis, :, :]) ** 2,
        axis=2
    ))
    
    # Set distances within terminal eta ligands to NaN
    for ligand in terminal_eta_ligands:
        ligand_array = np.array(list(ligand))
        rij[np.ix_(ligand_array, ligand_array)] = np.nan
    
    # Set diagonal to 1 to avoid division by zero
    np.fill_diagonal(rij, 1)

    # Compute Coulomb matrix with warning handling
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        coulomb_matrix = 1 / rij
        np.fill_diagonal(coulomb_matrix, 0)
        if w:
            logger.warning(f"Zero distance in fragment {fragment_id} of {mol.filepath} found.")
    
    # Store fragment data in molecule object
    if not hasattr(mol, 'fragments'):
        mol.fragments = {}

    priorities = np.array(mol.priorities[atoms].tolist())

    fragment_data = {
        "final_energy": final_energy,
        "convergence": convergence,
        "atoms": atoms,
        "core_indices": core_indices,
        "priorities": priorities,
        "elements": elements,
        "coordinates": final_coordinates,
        "coulomb_matrix": coulomb_matrix,
        "eta_ligands": terminal_eta_ligands
    }
    mol.fragments[fragment_id] = fragment_data
    return atoms, coulomb_matrix
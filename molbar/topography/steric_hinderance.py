
import numpy as np
from scipy.spatial.transform import Rotation as R
from molbar.utils.vector import Vector
from typing import Dict, Any, Tuple, List, Optional
from molbar.data.config import config
from molbar.utils.logger import logger


def has_path_between_atoms(full_cn_matrix: np.ndarray, atom1: int, atom2: int) -> bool:
    """
    Fast algorithm to check if a path exists between two atoms using connectivity matrix.
    
    Uses breadth-first search (BFS) with numpy operations for efficiency.
    
    Args:
        cn_matrix: Connectivity matrix where cn_matrix[i,j] > 0 indicates a bond
        atom1: Index of first atom
        atom2: Index of second atom
        
    Returns:
        True if a path exists between atom1 and atom2, False otherwise
    """
    cn_matrix = full_cn_matrix.copy()

    cn_matrix[atom1, atom2] = 0
    cn_matrix[atom2, atom1] = 0

    if atom1 == atom2:
        return True
    
    n_atoms = cn_matrix.shape[0]
    
    # Validate atom indices
    if atom1 < 0 or atom1 >= n_atoms or atom2 < 0 or atom2 >= n_atoms:
        return False
    
    # Convert connectivity matrix to boolean adjacency matrix
    adj_matrix = cn_matrix > 0
    
    # BFS using numpy arrays
    visited = np.zeros(n_atoms, dtype=bool)
    current_frontier = np.zeros(n_atoms, dtype=bool)
    next_frontier = np.zeros(n_atoms, dtype=bool)
    
    # Start BFS from atom1
    current_frontier[atom1] = True
    visited[atom1] = True
    
    while np.any(current_frontier):
        # Check if we've reached atom2
        if current_frontier[atom2]:
            return True
        
        # Find all neighbors of current frontier atoms
        # For each atom in current frontier, find its neighbors
        frontier_indices = np.where(current_frontier)[0]
        next_frontier.fill(False)
        
        for atom_idx in frontier_indices:
            # Get neighbors of this atom
            neighbors = adj_matrix[atom_idx] & ~visited
            next_frontier |= neighbors
        
        # Mark new frontier atoms as visited
        visited |= next_frontier
        
        # Update frontiers
        current_frontier, next_frontier = next_frontier, current_frontier
    
    return False


def _analyze_hindered_single_bonds(mol) -> None:
    """
    Analyze hindered single bonds in a molecule and update its rigidity matrix and fragments.
    
    This function identifies single bonds that are sterically hindered (restricted rotation)
    and merges the fragments connected by such bonds.
    
    Args:
        mol: Molecule object containing connectivity, rigidity, and fragment information
    """
    # Find candidate single bonds that are not already rigid
    candidate_bonds = _find_candidate_single_bonds(mol)
    if not candidate_bonds:
        return
    
    # Filter bonds based on geometric criteria (trigonal planar atoms)
    filtered_bonds = _filter_single_bonds_by_geometry(candidate_bonds, mol)
    
    if not filtered_bonds:
        return
    
    # Analyze steric hindrance for each filtered bond
    hindered_bonds, probabilities = _analyze_steric_hindrance_for_bonds(mol, filtered_bonds)
    #for i, bond in enumerate(hindered_bonds):
    #    print(f"Hindered bond detected: {bond} with probability {probabilities[i]:.2f}")
    if mol.constraints:
        bond_constraints = mol.constraints.get("bond_hindrance", None)
        if bond_constraints:
            for bond_constraint in bond_constraints:
                if bond_constraint["type"] == "steric":
                    atoms = bond_constraint["atoms"]
                    if mol.cn_matrix[atoms[0], atoms[1]] == 1:
                        if (atoms[0], atoms[1]) in hindered_bonds or (atoms[1], atoms[0]) in hindered_bonds:
                            continue
                        else:
                            hindered_bonds.append((atoms[0], atoms[1]))
                            probabilities.append(1.0)
                            logger.debug(f"Added hindered bond from constraint: {atoms[0]}-{atoms[1]}")
                    else:
                        logger.warning(f"Bond constraint {bond_constraint} is not a bond, skipping.")
    if not hindered_bonds:
        return
    
    mol.steric_bonds = hindered_bonds
    mol.steric_bond_probabilities = probabilities
    
    # Update core masks for fragment merging
    _update_core_masks(mol)
    
    # Merge fragments connected by hindered bonds
    _merge_fragments_for_hindered_bonds(mol, hindered_bonds)


def _find_candidate_single_bonds(mol) -> List[Tuple[int, int]]:
    """
    Find single bonds that are not already marked as rigid.
    
    Args:
        mol: Molecule object
        
    Returns:
        List of (atom1, atom2) tuples representing candidate bonds
    """
    # Create masks for non-rigid single bonds in upper triangular matrix
    rigid_mask = np.triu(mol.rigidity_matrix) == 0
    cn_mask = np.triu(mol.cn_matrix) == 1
    candidate_mask = rigid_mask & cn_mask
    
    ith_atoms, jth_atoms = np.where(candidate_mask)
    return [(i, j) for i, j in zip(ith_atoms, jth_atoms)]

def _analyze_nitrogen_neighbors(mol, atom_idx: int) -> bool:
    """
    Check if all neighbors of a nitrogen atom are planar (trigonal planar or bent).
    
    Args:
        mol: Molecule object
        atom_idx: Index of the nitrogen atom
        
    Returns:
        True if all neighbors are planar, False otherwise
    """
    neighbors = np.where(mol.cn_matrix[atom_idx] > 0)[0]
    return all(
        mol.geometry_classes[neighbor] in ["trigonal_planar", "bent"]
        for neighbor in neighbors
    )


def _is_amide_carbon(mol, atom_idx: int, exclude_atom: int) -> bool:
    """
    Check if an atom is an amide carbon (bonded to both O and N).
    
    Args:
        mol: Molecule object
        atom_idx: Index of the atom to check
        exclude_atom: Index of the bond partner to exclude from neighbor analysis
        
    Returns:
        True if the atom is a carbon bonded to both O and N (excluding the bond partner)
    """
    # Check if atom is carbon
    if mol.atomic_numbers[atom_idx] != 6:
        return False

    # Exclude atoms that are part of rings
    if atom_idx in mol.ring_atoms:
        return False
    
    # Get neighbors excluding the bond partner
    neighbors = np.where(mol.cn_matrix[atom_idx] > 0)[0]
    neighbors = [n for n in neighbors if n != exclude_atom]
    
    # Get atomic numbers of neighbors
    neighbor_atomic_numbers = [mol.atomic_numbers[n] for n in neighbors]
    
    # Check if neighbors include both oxygen (8) and nitrogen (7)
    has_oxygen = 8 in neighbor_atomic_numbers
    has_nitrogen = 7 in neighbor_atomic_numbers
    
    return has_oxygen and has_nitrogen

def _filter_single_bonds_by_geometry(
    bonds: List[Tuple[int, int]], 
    mol
) -> List[Tuple[int, int]]:
    """
    Filter bonds to only include those between trigonal planar atoms with coordination number 3.
    
    Args:
        bonds: List of bond tuples to filter
        mol: Molecule object
        
    Returns:
        Filtered list of bond tuples
    """
    filtered_bonds = []
    
    for i, j in bonds:
        # Check if fragments are truly rigid, otherwise assumptions from paper do not hold
        if not (mol.cn[i] == 3 and mol.cn[j] == 3):
            continue
        # Both atoms must be planar
        if not (mol.geometry_classes[i] == "trigonal_planar" and 
                mol.geometry_classes[j] == "trigonal_planar"):
            continue
        # If in ring, skip the bond (not covered by the paper's assumptions)
        if has_path_between_atoms(mol.cn_matrix, i, j):
            continue
        # For nitrogen atoms, verify all neighbors are planar (must be sp2 nitrogens to be atropisomeric)
        if mol.atomic_numbers[i] == 7 and not _analyze_nitrogen_neighbors(mol, i):
            continue
        if mol.atomic_numbers[j] == 7 and not _analyze_nitrogen_neighbors(mol, j):
            continue
        # Exclude bonds where one atom is an amide carbon, as they lower rotational barrier due to concerted dihedral rotation
        if _is_amide_carbon(mol, i, j) or _is_amide_carbon(mol, j, i):
            continue
        
        filtered_bonds.append((i, j))
    
    return filtered_bonds

def _analyze_steric_hindrance_for_bonds(mol, bonds: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Analyze steric hindrance for a set of bonds using machine learning prediction.
    
    Args:
        mol: Molecule object
        bonds: List of bond tuples to analyze
        
    Returns:
        List of bonds that are determined to be sterically hindered
    """
    hindered_bonds = []
    probabilities = []
    for bond in bonds:
        try:
            is_hindered, proba = _is_bond_sterically_hindered(mol, bond)
            logger.debug(f"Analyzed bond {[int(bond[0]+1), int(bond[1]+1)]}: Hindered={is_hindered}, Probability={proba:.2f}")
            if is_hindered:
                hindered_bonds.append(bond)
                probabilities.append(proba)
        except Exception as e:
            # Log warning but continue with other bonds
            logger.warning(f"Warning: Failed to analyze bond {bond}: {e}")
            continue
    
    return hindered_bonds, probabilities

def _is_bond_sterically_hindered(mol, bond: Tuple[int, int]) -> bool:
    """
    Determine if a specific bond is sterically hindered using ML prediction.
    
    Args:
        mol: Molecule object
        bond: Tuple of (atom1, atom2) indices
        
    Returns:
        True if the bond is sterically hindered, False otherwise
        probability of hindrance
    """
    trajectory, atomic_numbers, dihedrals = _generate_rotation_trajectory(mol, bond)
    if trajectory is None or atomic_numbers is None:
        return False
    config.steric_model.thr = mol.steric_thrs
    # Use the steric model to predict hindrance
    hindered, proba = config.steric_model.predict(trajectory, atomic_numbers, dihedrals)
    return hindered, proba


def _merge_fragments_for_hindered_bonds(mol, hindered_bonds: List[Tuple[int, int]]) -> None:
    """
    Merge molecular fragments connected by hindered bonds.
    
    Args:
        mol: Molecule object to modify
        hindered_bonds: List of bonds that are sterically hindered
    """
    for bond in hindered_bonds:
        try:
            mol.fragments = merge_fragments(bond, mol)
        except Exception as e:
            if mol.filepath:
                logger.warning(f"Warning for {mol.filepath}: Failed to merge fragments: {e}")
            else:
                logger.warning(f"Warning: Failed to merge fragments: {e}")
            continue


def _generate_rotation_trajectory(mol, bond: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Generate a 360-degree rotation trajectory around a bond for steric analysis.
    
    Args:
        mol: Molecule object
        bond: Tuple of (atom1, atom2) indices representing the rotation axis
        
    Returns:
        Tuple of (trajectory, atomic_numbers) or (None, None) if generation fails
    """
    try:
        # Find fragments containing the bond atoms
        fragment_data = _find_fragments_for_bond(mol, bond)
        if not fragment_data:
            return None, None
        
        # Align and prepare coordinates for rotation
        coord0_aligned, coord1_aligned, numbers0, numbers1, dihedrals = _prepare_fragment_coordinates(
            mol, bond, fragment_data
        )
        
        # Combine coordinates from both fragments
        coordinates = np.vstack((coord0_aligned, coord1_aligned[2:]))
        atomic_numbers = np.array(numbers0 + numbers1[2:])
        
        # Generate rotation trajectory
        trajectory = _create_rotation_trajectory(coordinates, len(coord0_aligned))
        return trajectory, atomic_numbers, dihedrals
        
    except Exception as e:
        print(f"Warning: Failed to generate trajectory for bond {bond}: {e}")
        return None, None, None


def _find_fragments_for_bond(mol, bond: Tuple[int, int]) -> Optional[Dict[str, Any]]:
    """
    Find the fragments containing the bond atoms and determine rotation setup.
    
    Args:
        mol: Molecule object
        bond: Bond tuple (atom1, atom2)
        
    Returns:
        Dictionary with fragment information or None if setup fails
    """
    fragment_data = {}
    
    for fragment in mol.fragments.values():
        fragment_atoms = np.array(fragment["atoms"])
        core_atoms = np.array(fragment_atoms[fragment["core_indices"]])
        
        if bond[0] in core_atoms or bond[1] in core_atoms:
            bond_indices = [
                np.where(fragment_atoms == bond[0])[0][0] if bond[0] in fragment_atoms else None,
                np.where(fragment_atoms == bond[1])[0][0] if bond[1] in fragment_atoms else None
            ]
            
            # Filter out None values
            bond_indices = [idx for idx in bond_indices if idx is not None]
            if not bond_indices:
                continue
                
            fragment_indices = [
                idx for idx, atom in enumerate(fragment_atoms) 
                if atom not in bond
            ]

            fragment_data[f"fragment_{bond[0] in core_atoms}"] = {
                "fragment": fragment,
                "bond_indices": bond_indices,
                "fragment_indices": fragment_indices,
                "fragment_atoms": fragment_atoms,
                "is_first": bond[0] in core_atoms
            }
    
    return fragment_data if len(fragment_data) == 2 else None


def _prepare_fragment_coordinates(
    mol, 
    bond: Tuple[int, int], 
    fragment_data: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """
    Prepare and align fragment coordinates for rotation trajectory generation.
    
    Args:
        mol: Molecule object
        bond: Bond tuple
        fragment_data: Dictionary containing fragment information
        
    Returns:
        Tuple of (coord0_aligned, coord1_aligned, numbers0, numbers1)
    """
    # Process first fragment (contains bond[0] in core)
    frag0_data = fragment_data["fragment_True"]
    fragment0 = frag0_data["fragment"]
    bond_indices0 = frag0_data["bond_indices"]
    fragment_indices0 = frag0_data["fragment_indices"]
    fragment_atoms0 = frag0_data["fragment_atoms"]

    order0 = fragment_indices0 + bond_indices0
    coord0 = fragment0["coordinates"][order0]
    numbers0 = mol.atomic_numbers[fragment_atoms0[order0]].tolist()

    # Center and align first fragment
    coord0_centered = coord0 - coord0[-2]  # Center on first bond atom
    bond_length0 = np.linalg.norm(coord0_centered[-2] - coord0_centered[-1])
    rot0, _ = R.align_vectors([[bond_length0, 0, 0]], [coord0_centered[-1]])
    coord0_aligned = rot0.apply(coord0_centered)
    
    # Process second fragment
    frag1_data = fragment_data["fragment_False"]
    fragment1 = frag1_data["fragment"]
    bond_indices1 = frag1_data["bond_indices"]
    fragment_indices1 = frag1_data["fragment_indices"]
    fragment_atoms1 = frag1_data["fragment_atoms"]
    
    order1 = bond_indices1 + fragment_indices1
    coord1 = fragment1["coordinates"][order1]
    numbers1 = mol.atomic_numbers[fragment_atoms1[order1]].tolist()
    
    # Center and align second fragment
    coord1_centered = coord1 - coord1[0]  # Center on bond atom
    bond_length1 = np.linalg.norm(coord1_centered[0] - coord1_centered[1])
    rot1, _ = R.align_vectors([[bond_length1, 0, 0]], [coord1_centered[1]])
    coord1_aligned = rot1.apply(coord1_centered)

    # Calculate dihedral angle indices for all neighbor combinations
    atoms_in_order = fragment_atoms0[order0].tolist() + fragment_atoms1[fragment_indices1].tolist()
    bond_atom_indices = (len(order0) - 2, len(order0) - 1)
    cn_matrix = mol.cn_matrix[np.ix_(atoms_in_order, atoms_in_order)]
    
    # Find neighbors excluding the bond atoms themselves
    first_neighbors = np.where(cn_matrix[bond_atom_indices[0]] > 0)[0]
    first_neighbors = [n for n in first_neighbors if n != bond_atom_indices[1]]
    
    second_neighbors = np.where(cn_matrix[bond_atom_indices[1]] > 0)[0]
    second_neighbors = [n for n in second_neighbors if n != bond_atom_indices[0]]
    
    # Create all possible dihedral angle definitions
    dihedrals = [
        [n1, bond_atom_indices[0], bond_atom_indices[1], n2]
        for n1 in first_neighbors
        for n2 in second_neighbors
    ]
    
    return coord0_aligned, coord1_aligned, numbers0, numbers1, dihedrals


def _create_rotation_trajectory(coordinates: np.ndarray, cut_index: int) -> np.ndarray:
    """
    Create a 360-degree rotation trajectory around the x-axis.
    
    Args:
        coordinates: Combined molecular coordinates
        cut_index: Index where to split for rotation (atoms after this index are rotated)
        
    Returns:
        Array of shape (360, n_atoms, 3) containing the rotation trajectory
    """
    trajectory = []
    
    for angle in range(360):
        rotation = R.from_euler('x', angle, degrees=True)
        rotated_coordinates = coordinates.copy()
        rotated_coordinates[cut_index:] = rotation.apply(rotated_coordinates[cut_index:])
        trajectory.append(rotated_coordinates)
    
    return np.array(trajectory)

def _update_core_masks(mol) -> None:
    """
    Update core masks for each fragment to enable proper fragment merging.
    
    Args:
        mol: Molecule object to modify
    """
    for fragment in mol.fragments.values():
        core_mask = np.zeros(fragment["atoms"].shape[0], dtype=bool)
        core_mask[fragment["core_indices"]] = True
        fragment["core_mask"] = core_mask


def merge_fragments(bond: Tuple[int, int], mol) -> Dict[int, Dict[str, Any]]:
    """
    Merge molecular fragments connected by a sterically hindered bond.
    
    This function combines two fragments that are connected by a rigid bond,
    aligning them properly and creating a new fragment structure.
    
    Args:
        bond: Tuple of (atom1, atom2) indices representing the connecting bond
        mol: Molecule object containing fragment information
        
    Returns:
        Dictionary of updated fragments with the merged result
        
    Raises:
        ValueError: If bond atoms are not found in fragments or neighbors cannot be found
    """
    # Find which fragments contain the bond atoms in their core
    core_atoms = [
        list(set(fragment["atoms"][fragment["core_mask"]].tolist())) 
        for fragment in mol.fragments.values()
    ]
    
    first_fragment_idx = _find_fragment_containing_atom(core_atoms, bond[0])
    second_fragment_idx = _find_fragment_containing_atom(core_atoms, bond[1])
    
    if first_fragment_idx is None or second_fragment_idx is None:
        raise ValueError(f"Bond atoms {bond} not found in any fragment core.")
    
    # Get fragment objects
    first_fragment = mol.fragments[first_fragment_idx]
    second_fragment = mol.fragments[second_fragment_idx]
    
    # Find atom indices within each fragment
    fragment_indices = _get_bond_indices_in_fragments(bond, first_fragment, second_fragment)

    # Align fragments based on the bond
    _align_fragments_for_merging(first_fragment, second_fragment, fragment_indices)
    
    # Combine the fragments
    combined_data = _combine_aligned_fragments(first_fragment, second_fragment, fragment_indices)
    
    # Find neighboring atoms for dihedral calculation
    neighbors = _find_dihedral_neighbors(bond, mol.cn_matrix)

    # Idealize the atropisomeric structure
    _apply_atropisomeric_idealization(mol.coordinates, combined_data, bond, neighbors, first_fragment)
    
    # Calculate molecular properties
    coulomb_matrix = _calculate_coulomb_matrix(combined_data["coordinates"])
    
    # Create the result structure
    result = _create_merged_fragment_result(combined_data, coulomb_matrix)

    # Vectorized assignment instead of nested loops
    result_atoms = result[0]["atoms"]
    first_mask = np.isin(result_atoms, first_fragment["atoms"])
    second_mask = np.isin(result_atoms, second_fragment["atoms"])
    
    # Create meshgrid of indices for cross-fragment interactions
    first_indices = np.where(first_mask)[0]
    second_indices = np.where(second_mask)[0]
    
    if len(first_indices) > 0 and len(second_indices) > 0:
        # Get the corresponding atom indices in the original molecule
        first_atoms = result_atoms[first_indices]
        second_atoms = result_atoms[second_indices]
        
        # Create meshgrids for vectorized assignment
        first_mesh, second_mesh = np.meshgrid(first_atoms, second_atoms, indexing='ij')
        coulomb_mesh_i, coulomb_mesh_j = np.meshgrid(first_indices, second_indices, indexing='ij')
        
        # Vectorized assignment to unified_coulomb_matrix
        mol.unified_coulomb_matrix[first_mesh, second_mesh] = coulomb_matrix[coulomb_mesh_i, coulomb_mesh_j]
        mol.unified_coulomb_matrix[second_mesh, first_mesh] = coulomb_matrix[coulomb_mesh_i, coulomb_mesh_j]
        
        # Vectorized assignment to rigidity_matrix
        mol.rigidity_matrix[first_mesh, second_mesh] = 1
        mol.rigidity_matrix[second_mesh, first_mesh] = 1

    # Add remaining unchanged fragments
    _add_remaining_fragments(result, mol.fragments, first_fragment_idx, second_fragment_idx)
    return result


def _find_fragment_containing_atom(core_atoms: List[List[int]], atom: int) -> Optional[int]:
    """Find which fragment contains the specified atom in its core."""
    for idx, fragment_core in enumerate(core_atoms):
        if atom in fragment_core:
            return idx
    return None


def _get_bond_indices_in_fragments(
    bond: Tuple[int, int], 
    first_fragment: Dict[str, Any], 
    second_fragment: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """Get the indices of bond atoms within their respective fragments."""
    fif_index = np.where(first_fragment["atoms"] == bond[0])[0]
    sif_index = np.where(first_fragment["atoms"] == bond[1])[0]
    sis_index = np.where(second_fragment["atoms"] == bond[1])[0]
    fis_index = np.where(second_fragment["atoms"] == bond[0])[0]
    
    return {
        "first_in_first": fif_index,
        "second_in_first": sif_index,
        "second_in_second": sis_index,
        "first_in_second": fis_index
    }


def _align_fragments_for_merging(
    first_fragment: Dict[str, Any], 
    second_fragment: Dict[str, Any], 
    indices: Dict[str, np.ndarray]
) -> None:
    """Align both fragments to prepare for merging."""
    align_fragment(first_fragment, indices["first_in_first"], indices["second_in_first"])
    align_fragment(second_fragment, indices["first_in_second"], indices["second_in_second"])


def _combine_aligned_fragments(
    first_fragment: Dict[str, Any], 
    second_fragment: Dict[str, Any], 
    indices: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Combine the aligned fragments into a single structure."""
    combined_coordinates, combined_atoms, combined_mask, combined_priorities = combine_fragments(
        first_fragment, second_fragment, 
        indices
    )
    
    return {
        "coordinates": combined_coordinates,
        "atoms": combined_atoms,
        "core_mask": combined_mask,
        "priorities": combined_priorities
    }


def _find_dihedral_neighbors(bond: Tuple[int, int], cn_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
    """Find all neighboring atoms for dihedral angle calculation."""
    first_neighbors, second_neighbors = find_neighbors(bond, cn_matrix)
    
    if not first_neighbors or not second_neighbors:
        raise ValueError(
            "Could not find valid neighbors for dihedral calculation during atropisomerism analysis."
        )
    
    return first_neighbors, second_neighbors


def _apply_atropisomeric_idealization(
    mol_coordinates: np.ndarray,
    combined_data: Dict[str, np.ndarray], 
    bond: Tuple[int, int], 
    neighbors: Tuple[List[int], List[int]], 
    first_fragment: Dict[str, Any]
) -> None:
    """Apply idealized dihedral angles to the combined structure."""
    first_neighbors, second_neighbors = neighbors
    
    # Calculate all possible dihedral angles and find the one closest to ±90°
    best_dihedral_info = _find_best_dihedral_configuration(
        mol_coordinates, combined_data, bond, first_neighbors, second_neighbors
    )

    if best_dihedral_info is None:
        return  # No valid dihedral found
    
    #if np.abs(best_dihedral_info[1]-best_dihedral_info[2]) > 60.0:
    #    return # Deviation too large, skip idealization
    
    dihedral_atoms, indices, target_dihedral = best_dihedral_info

    _idealize_atropisomer(combined_data["coordinates"], indices, first_fragment, target_dihedral)


def _find_best_dihedral_configuration(
    mol_coordinates: np.ndarray,
    combined_data: Dict[str, np.ndarray],
    bond: Tuple[int, int],
    first_neighbors: List[int],
    second_neighbors: List[int]
) -> Optional[Tuple[List[int], float, float]]:
    """
    Find the dihedral configuration closest to ±90° from all possible combinations.
    
    Args:
        mol_coordinates: Original molecule coordinates
        combined_data: Combined molecular data
        bond: The central bond (atom1, atom2)
        first_neighbors: Neighbors of the first bond atom
        second_neighbors: Neighbors of the second bond atom
        
    Returns:
        Tuple of (dihedral_atoms, current_angle, target_angle) or None if no valid dihedral
    """
    best_deviation = float('inf')
    best_config = None
    
    # Try all combinations of neighbors
    for first_neighbor in first_neighbors:
        for second_neighbor in second_neighbors:
            dihedral_atoms = [first_neighbor, bond[0], bond[1], second_neighbor]
            # Check if all atoms exist in the combined structure
            indices = []
            for atom in dihedral_atoms:
                atom_indices = np.where(combined_data["atoms"] == atom)[0]
                if len(atom_indices) == 0:
                    break  # Atom not found, skip this combination
                indices.append(atom_indices[0])
            
            if len(indices) != 4:
                continue  # Not all atoms found
            
            # Calculate dihedral angle
            try:
                dihedral_coords = mol_coordinates[dihedral_atoms]
                current_dihedral = Vector(dihedral_coords).calculate_dihedral()
                
                # Find which target (±90°) is closer
                deviations = [abs(90.0 - current_dihedral), abs(-90.0 - current_dihedral)]
                min_deviation = min(deviations)
                target_dihedral = 90.0 if deviations[0] < deviations[1] else -90.0
                # Keep track of the best configuration
                if min_deviation < best_deviation:
                    best_deviation = min_deviation
                    best_config = (dihedral_atoms, indices, target_dihedral)
                    
            except Exception:
                continue  # Skip if dihedral calculation fails
    
    return best_config


def _create_merged_fragment_result(
    combined_data: Dict[str, np.ndarray], 
    coulomb_matrix: np.ndarray
) -> Dict[int, Dict[str, Any]]:
    """Create the result dictionary for the merged fragment."""
    return {
        0: {
            "final_energy": np.nan,
            "convergence": np.nan,
            "coordinates": combined_data["coordinates"],
            "atoms": combined_data["atoms"],
            "core_mask": combined_data["core_mask"],
            "core_indices": np.where(combined_data["core_mask"])[0],
            "coulomb_matrix": coulomb_matrix,
            "priorities": combined_data["priorities"]
        }
    }


def _add_remaining_fragments(
    result: Dict[int, Dict[str, Any]], 
    original_fragments: Dict[int, Dict[str, Any]], 
    merged_fragment1: int, 
    merged_fragment2: int
) -> None:
    """Add fragments that were not involved in the merging to the result."""
    next_index = 1
    for key, fragment in original_fragments.items():
        if key not in {merged_fragment1, merged_fragment2}:
            result[next_index] = fragment.copy()
            next_index += 1

def align_fragment(fragment: Dict[str, np.ndarray], index1: np.ndarray, index2: np.ndarray) -> None:
    """
    Align fragment coordinate system based on bond atoms.
    
    Centers the fragment on the first atom and aligns the bond along the x-axis.
    
    Args:
        fragment: Fragment dictionary containing coordinates
        index1: Index of the first bond atom (center point)
        index2: Index of the second bond atom (alignment target)
    """
    if len(index1) == 0 or len(index2) == 0:
        raise ValueError("Bond atom indices not found in fragment")
    
    # Center fragment on first atom
    fragment["coordinates"] -= fragment["coordinates"][index1[0]]
    
    # Align bond vector with x-axis
    bond_vector = fragment["coordinates"][index2[0]]
    bond_length = np.linalg.norm(bond_vector)
    
    if bond_length > 1e-10:  # Avoid division by zero
        rotation, _ = R.align_vectors(np.array([[bond_length, 0, 0]]), bond_vector.reshape(1, -1))
        fragment["coordinates"] = rotation.apply(fragment["coordinates"])
        fragment["coordinates"][index2[0]] = np.array([bond_length, 0, 0])


def combine_fragments(
    fragment1: Dict[str, np.ndarray],
    fragment2: Dict[str, np.ndarray],
    indices: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine coordinates, atoms, and masks of two aligned fragments.
    
    Removes duplicate bond atoms from the second fragment to avoid overlaps.
    
    Args:
        fragment1: First fragment dictionary
        fragment2: Second fragment dictionary  
        indices: Dictionary of bond atom indices in both fragments
        
    Returns:
        Tuple of (combined_coordinates, combined_atoms, combined_mask)
    """
    # Create mask to exclude duplicate bond atoms from second fragment
    mask = np.ones(fragment2["coordinates"].shape[0], dtype=bool)
    mask[indices["second_in_second"]] = False
    mask[indices["first_in_second"]] = False
    
    # Filter second fragment to remove duplicates
    filtered_coordinates = fragment2["coordinates"][mask]
    filtered_atoms = fragment2["atoms"][mask]
    filtered_mask = fragment2["core_mask"][mask]
    filtered_priorities = fragment2["priorities"][mask]

    # Atropisomeric atoms should always be in the core
    fragment1["core_mask"][indices["first_in_first"][0]] = True
    fragment1["core_mask"][indices["second_in_first"][0]] = True
    
    # Combine fragments
    combined_coordinates = np.vstack([fragment1["coordinates"], filtered_coordinates])
    combined_atoms = np.concatenate([fragment1["atoms"], filtered_atoms])
    combined_mask = np.concatenate([fragment1["core_mask"], filtered_mask])
    combined_priorities = np.concatenate([fragment1["priorities"], filtered_priorities])
    
    return combined_coordinates, combined_atoms, combined_mask, combined_priorities


def find_neighbors(bond: Tuple[int, int], cn_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
    """
    Find all neighboring atoms of bond atoms for dihedral angle calculations.
    
    Args:
        bond: Tuple of (atom1, atom2) indices
        cn_matrix: Connectivity matrix
        
    Returns:
        Tuple of (neighbors_of_atom1, neighbors_of_atom2) excluding the bond atoms themselves
    """
    # Find all neighbors of first bond atom (excluding second bond atom)
    first_neighbors = np.argwhere(cn_matrix[bond[0]]).flatten()
    first_neighbors = [atom for atom in first_neighbors if atom != bond[1]]
    
    # Find all neighbors of second bond atom (excluding first bond atom)
    second_neighbors = np.argwhere(cn_matrix[bond[1]]).flatten()
    second_neighbors = [atom for atom in second_neighbors if atom != bond[0]]
    
    return first_neighbors, second_neighbors


def _idealize_atropisomer(
    combined_coordinates: np.ndarray,
    indices: np.ndarray,
    fragment: Dict[str, np.ndarray],
    target_dihedral: float
) -> None:
    """
    Apply ideal dihedral rotation to create atropisomeric structure.
    
    Rotates part of the molecule to achieve ideal ±90° dihedral angles
    characteristic of atropisomeric compounds.
    
    Args:
        combined_coordinates: Combined molecular coordinates to modify in-place
        indices: Indices of atoms defining the dihedral angle
        fragment: Reference fragment for determining rotation split point
        target_dihedral: Target dihedral angle (±90°) in degrees
    """
    if len(indices) < 4:
        raise ValueError("Need at least 4 atoms to define a dihedral angle")
    # Calculate required rotation
    current_dihedral = Vector(combined_coordinates[indices]).calculate_dihedral()
    if target_dihedral == -90.0:
        target_dihedral = 270.0  # Use 270° instead of -90° for consistency
    rotation_angle = target_dihedral - current_dihedral
    #print(target_dihedral, current_dihedral, rotation_angle)
    rotation = R.from_euler('x', rotation_angle, degrees=True)
    
    # Apply rotation to second part of the molecule
    split_point = fragment["atoms"].shape[0]
    combined_coordinates[split_point:] = rotation.apply(combined_coordinates[split_point:])
    #print(Vector(combined_coordinates[indices]).calculate_dihedral())


def _calculate_coulomb_matrix(coordinates: np.ndarray) -> np.ndarray:
    """
    Calculate Coulomb matrix from molecular coordinates.
    
    The Coulomb matrix represents electrostatic interactions between atoms
    as 1/r_ij where r_ij is the distance between atoms i and j.
    
    Args:
        coordinates: Array of atomic coordinates, shape (n_atoms, 3)
        
    Returns:
        Symmetric Coulomb matrix, shape (n_atoms, n_atoms)
    """
    # Calculate pairwise distances
    diff = coordinates[:, None] - coordinates[None, :]
    distances = np.linalg.norm(diff, axis=2)
    
    # Avoid division by zero on diagonal
    np.fill_diagonal(distances, 1.0)

    # Calculate Coulomb matrix (1/r_ij)
    coulomb_matrix = 1.0 / (distances + 1e-8)

    # Set diagonal to zero (no self-interaction)
    np.fill_diagonal(coulomb_matrix, 0.0)
    
    return coulomb_matrix







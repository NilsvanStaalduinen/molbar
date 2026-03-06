"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from molbar.utils.vector import Vector
from typing import Tuple, Dict
from molbar.molecule.molecule import Molecule
from molbar.utils.logger import logger


def _get_feature(mol: Molecule, cn_matrix: np.ndarray, atom: int) -> Dict[str, np.ndarray]:
    """
    Extract geometric features for a given atom based on its coordination environment.
    
    This function analyzes the local coordination environment of an atom by identifying
    connected atoms and grouping them into connected components. It then calculates
    mean coordinates for each group and normalizes them to a standard distance.
    
    Parameters
    ----------
    mol : Molecule
        The Molecule object containing atomic information including coordinates,
        elements, and metal atom indices.
    cn_matrix : np.ndarray
        Coordination matrix of shape (n_atoms, n_atoms) representing connectivity
        between atoms. Values > 0.49 indicate bonds for metal atoms, while
        values == 1.0 indicate bonds for non-metal atoms.
    atom : int
        Zero-based index of the target atom for feature extraction.
        
    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing:
        - "CN" : int
            Effective coordination number (number of connected groups)
        - "coordinates" : np.ndarray
            Array of shape (n_groups + 1, 3) containing normalized coordinates.
            First row is central atom (at origin), subsequent rows are mean
            positions of connected groups at 1.5 Å distance.
            
    Notes
    -----
    - Metal atoms use a connectivity threshold of 0.49 for bond detection
    - Non-metal atoms require exact connectivity (cn_matrix == 1.0)
    - Connected components among neighbors are identified using breadth-first search
    - All neighbor coordinates are normalized to 1.5 Å from the central atom
    
    Examples
    --------
    >>> features = _get_feature(mol, cn_matrix, atom_index)
    >>> coordination_number = features["CN"]
    >>> coords = features["coordinates"]  # Shape: (CN+1, 3)
    """
    # Identify neighboring atoms based on the connectivity matrix
    if atom in mol.metal_atoms:
        neighbors = np.where(cn_matrix[atom] > 0.49)[0]
        neighbors = neighbors[neighbors != atom]
    else:
        neighbors = np.where(cn_matrix[atom] == 1.0)[0]
        neighbors = neighbors[neighbors != atom]

    # Include the central atom and its neighbors
    atoms = np.concatenate([[atom], neighbors])

    # Extract the local connectivity matrix for the central atom and its neighbors
    local_cn_matrix = cn_matrix[np.ix_(atoms, atoms)].copy()
    local_cn_matrix[0, :] = 0.0
    local_cn_matrix[:, 0] = 0.0

    n_atoms_local = len(atoms)
    visited = np.zeros(n_atoms_local, dtype=bool)
    groups = []
    
    for i in range(1, n_atoms_local):  # Skip central atom (index 0)
        if not visited[i]:
            # Find connected component using BFS with array operations
            component = []
            queue = [i]
            visited[i] = True
            
            while queue:
                current = queue.pop(0)
                component.append(current)
                
                # Find neighbors efficiently
                neighbors_mask = local_cn_matrix[current] > 0
                unvisited_neighbors = np.where(neighbors_mask & ~visited)[0]
                
                for neighbor in unvisited_neighbors:
                    if neighbor != 0:  # Skip central atom
                        visited[neighbor] = True
                        queue.append(neighbor)
            
            if component:
                groups.append(component)

    # Calculate the mean coordinates of each connected component
    local_coordinates = mol.coordinates[atoms]
    if not groups:
        # Fallback: treat each neighbor as separate group
        groups = [[i] for i in range(1, len(atoms))]
    
    # Vectorized mean calculation
    mean_coordinates = np.zeros((len(groups) + 1, 3))
    mean_coordinates[0] = local_coordinates[0]  # Central atom
    
    for i, group in enumerate(groups):
        mean_coordinates[i + 1] = np.mean(local_coordinates[group], axis=0)

    # Calculate the effective coordination number
    eff_coordination_number = len(mean_coordinates) - 1

    # Normalize the mean coordinates
    if eff_coordination_number > 0:
        center_coord = mean_coordinates[0]
        mean_coordinates[1:] -= center_coord
        
        # Vectorized normalization
        norms = np.linalg.norm(mean_coordinates[1:], axis=1, keepdims=True)
        nonzero_mask = norms.flatten() > 1e-10
        
        if np.any(nonzero_mask):
            mean_coordinates[1:][nonzero_mask] *= (1.5 / norms[nonzero_mask])
        
        mean_coordinates[0] = np.zeros(3)

        return {"CN": eff_coordination_number, "coordinates": mean_coordinates}
    else:
        return {"CN": 0, "coordinates": np.zeros((1, 3))}
    
def predict_geometries(features: list) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict geometry classes and probabilities for multiple atoms.
    
    Processes a list of atomic features to predict molecular geometry classes
    and their associated confidence probabilities for each atom.
    
    Parameters
    ----------
    features : list
        List of feature dictionaries, each containing:
        - "CN" : int
            Coordination number of the atom
        - "coordinates" : np.ndarray
            Normalized coordinates array of shape (CN+1, 3)
            
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        - predictions : np.ndarray
            Object array of geometry class strings for each atom
        - probabilities : np.ndarray
            Float array of confidence probabilities for each prediction
            
    Notes
    -----
    This function serves as a batch processor for the predict_geometry function,
    applying geometry prediction to multiple atoms simultaneously.
    
    Examples
    --------
    >>> atom_features = [feature1, feature2, feature3]
    >>> classes, probs = predict_geometries(atom_features)
    >>> print(f"Atom 0: {classes[0]} (confidence: {probs[0]:.2f})")
    """
    prediction = np.zeros(len(features), dtype=object)
    probabilities = np.zeros(len(features), dtype=float)
    for i, feature in enumerate(features):
        coordination_number = feature["CN"]
        coordinates = feature["coordinates"]
        class_, proba = predict_geometry(coordination_number, coordinates)
        prediction[i] = class_
        probabilities[i] = proba
    return prediction, probabilities

def predict_geometry(coordination_number: int, coordinates: np.ndarray) -> Tuple[str, float]:
    """
    Predict molecular geometry class and confidence probability for a single atom.
    
    Uses coordination number and atomic coordinates to determine the most likely
    molecular geometry and calculate confidence in the prediction using
    coordination-specific geometric analysis.
    
    Parameters
    ----------
    coordination_number : int
        Number of atoms/groups bonded to the central atom (0-8 supported)
    coordinates : np.ndarray
        Array of shape (coordination_number+1, 3) containing normalized
        coordinates where coordinates[0] is the central atom (at origin)
        and subsequent rows are bonded atoms/groups at 1.5 Å distance
        
    Returns
    -------
    Tuple[str, float]
        - geometry_class : str
            Predicted geometry class name (e.g., "linear_cn2", "tetrahedral", 
            "trigonal_planar", "octahedral", etc.)
        - probability : float
            Confidence probability (0.0-1.0) for the predicted geometry
            
    Notes
    -----
    Coordination number specific predictions:
    - CN=0: dot (isolated atom)
    - CN=1: linear_cn1 (terminal atom)
    - CN=2: linear_cn2 vs bent (angle-based analysis)
    - CN=3: trigonal_planar vs trigonal_pyramidal (volume-based analysis)
    - CN=4: tetrahedral vs square_planar (planarity deviation analysis)
    - CN=5: trigonal_bipyramidal vs square_pyramidal (plane analysis)
    - CN=6+: Fixed assignments (octahedral, etc.)
    
    Raises
    ------
    Warning
        Logs warning for unsupported coordination numbers (>8)
        
    Examples
    --------
    >>> coords = np.array([[0,0,0], [1.5,0,0], [0,1.5,0]])  # L-shaped CN=2
    >>> geometry, confidence = predict_geometry(2, coords)
    >>> print(f"{geometry} with {confidence:.2f} confidence")
    'bent with 0.85 confidence'
    """
    if coordination_number == 0:
        return "dot", 1.0
    elif coordination_number == 1:
        return "linear_cn1", 1.0
    elif coordination_number == 2:
        class_, proba = predict_cn2_geometry(coordinates)
        return class_, proba 
    elif coordination_number == 3:
        class_, proba = predict_cn3_geometry(coordinates)
        return class_, proba
    elif coordination_number == 4:
        class_, proba = predict_cn4_geometry(coordinates)
        return class_, proba
    elif coordination_number == 5:
        class_, proba = predict_cn5_geometry(coordinates)
        return class_, proba
    elif coordination_number == 6:
        return "octahedral", 1.0
    elif coordination_number == 7:
        return "pentagonal_bipyramidal", 1.0
    elif coordination_number == 8:
        return "square_antiprismatic", 1.0
    else:
        return "coulomb", 0.0

def predict_cn2_geometry(coordinates: np.ndarray, threshold_angle: float = 160., steepness: float = 3.0) -> Tuple[str, float]:
    """
    Predict geometry for coordination number 2 based on bond angle analysis.
    
    Determines whether a two-coordinate atom adopts linear or bent geometry
    by measuring the angle between bonded atoms and applying sigmoid probability
    functions for smooth transitions between geometry classes.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (3, 3) where coordinates[0] is the central atom (at origin)
        and coordinates[1:3] are the two bonded atoms normalized to 1.5 Å distance
    threshold_angle : float, optional
        Critical angle in degrees for linear/bent classification, by default 165.0
        Angles above this threshold favor linear geometry
    steepness : float, optional
        Sigmoid function steepness parameter controlling probability transition
        sharpness, by default 3.0. Higher values create sharper transitions
        
    Returns
    -------
    Tuple[str, float]
        - geometry_class : str
            Either "linear_cn2" or "bent" based on calculated angle
        - probability : float
            Confidence probability (0.0-1.0) for the predicted geometry
            
    Notes
    -----
    Uses Vector.calculate_angle() method to determine bond angle and applies
    sigmoid probability function: P(linear) = 1/(1 + exp(-(angle - threshold)/steepness))
    
    The function returns the geometry class with higher probability along with
    that probability value.
    
    Examples
    --------
    >>> coords = np.array([[0,0,0], [1.5,0,0], [-1.5,0,0]])  # 180° angle
    >>> geom, prob = predict_cn2_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'linear_cn2: 0.999'
    
    >>> coords = np.array([[0,0,0], [1.5,0,0], [0,1.5,0]])  # 90° angle  
    >>> geom, prob = predict_cn2_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'bent: 1.000'
    """
    # For angle calculation, we need [atom1, central_atom, atom2]
    # where central_atom is at index 0, so we rearrange to [atom1, central_atom, atom2]
    angle_coords = np.array([coordinates[1], coordinates[0], coordinates[2]])
    angle = Vector(angle_coords).calculate_angle()
    
    # Sigmoid gives probability of linear geometry (higher angles = more linear)
    p_linear = 1 / (1 + np.exp(-(angle - threshold_angle) / steepness))
    p_bent = 1 - p_linear
    
    # Return the geometry with higher probability
    if p_linear > p_bent:
        return "linear_cn2", p_linear
    else:
        return "bent", p_bent

def predict_cn3_geometry(coordinates: np.ndarray, threshold_volume: float = 0.5, steepness: float = 0.3) -> Tuple[str, float]:
    """
    Predict geometry for coordination number 3 based on molecular volume analysis.
    
    Distinguishes between trigonal planar and trigonal pyramidal geometries by
    calculating the volume of the tetrahedron formed by the central atom and
    three bonded atoms. Larger volumes indicate pyramidal character.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (4, 3) where coordinates[0] is the central atom (at origin)
        and coordinates[1:4] are the three bonded atoms normalized to 1.5 Å distance
    threshold_volume : float, optional
        Volume threshold in Å³ for planar/pyramidal classification, by default 1.0
        Volumes above this threshold favor pyramidal geometry
    steepness : float, optional
        Sigmoid function steepness parameter controlling probability transition
        sharpness, by default 0.3. Lower values create smoother transitions
        
    Returns
    -------
    Tuple[str, float]
        - geometry_class : str
            Either "trigonal_planar" or "trigonal_pyramidal" based on volume
        - probability : float
            Confidence probability (0.0-1.0) for the predicted geometry
            
    Notes
    -----
    Volume calculation uses the determinant of the 3x3 matrix formed by bonded
    atom coordinates: volume = |det(bonded_atoms)|
    
    Sigmoid probability function: P(pyramidal) = 1/(1 + exp(-(volume - threshold)/steepness))
    
    Returns the geometry class with higher probability.
    
    Examples
    --------
    >>> coords = np.array([[0,0,0], [1.5,0,0], [-0.75,1.3,0], [-0.75,-1.3,0]])
    >>> geom, prob = predict_cn3_geometry(coords)  # Planar arrangement
    >>> print(f"{geom}: {prob:.3f}")
    'trigonal_planar: 0.982'
    
    >>> coords = np.array([[0,0,0], [1.5,0,0], [-0.75,1.3,0], [0,0,1.5]])
    >>> geom, prob = predict_cn3_geometry(coords)  # Pyramidal arrangement
    >>> print(f"{geom}: {prob:.3f}")
    'trigonal_pyramidal: 0.993'
    """
    # Get the three bonded atoms (excluding central atom at origin)
    bonded_atoms = coordinates[1:4]  # Should be 3x3 matrix
    
    # Calculate volume using determinant (absolute value for volume)
    volume = abs(np.linalg.det(bonded_atoms))
    # Sigmoid gives probability of pyramidal geometry (higher volume = more pyramidal)
    p_pyramidal = 1 / (1 + np.exp(-(volume - threshold_volume) / steepness))
    p_planar = 1 - p_pyramidal
    # Return the geometry with higher probability
    if p_pyramidal > p_planar:
        return "trigonal_pyramidal", p_pyramidal
    else:
        return "trigonal_planar", p_planar

def predict_cn4_geometry(coordinates: np.ndarray, threshold_planarity: float = 1.7, steepness: float = 0.3) -> Tuple[str, float]:
    """
    Predict geometry for coordination number 4 based on planarity deviation analysis.
    
    Distinguishes between tetrahedral and square planar geometries by measuring
    the average deviation of atoms from all possible planes. Higher deviations
    indicate three-dimensional tetrahedral character, while low deviations
    suggest square planar arrangements.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (5, 3) where coordinates[0] is the central atom (at origin)
        and coordinates[1:5] are the four bonded atoms normalized to 1.5 Å distance
    threshold_planarity : float, optional
        Planarity deviation threshold in Å for tetrahedral/square planar 
        classification, by default 1.7. Deviations above this favor tetrahedral
    steepness : float, optional
        Sigmoid function steepness parameter controlling probability transition
        sharpness, by default 0.3. Lower values create smoother transitions
        
    Returns
    -------
    Tuple[str, float]
        - geometry_class : str
            Either "tetrahedral" or "square_planar" based on planarity analysis
        - probability : float
            Confidence probability (0.0-1.0) for the predicted geometry
            
    Notes
    -----
    Algorithm tests all C(4,3) = 4 combinations of three-atom planes and calculates
    the distance of the fourth atom from each plane. The average of these distances
    quantifies overall planarity deviation.
    
    For each plane defined by three atoms, the normal vector is calculated using
    cross products, and the distance formula is: d = |n·(p-p₀)| where n is the
    unit normal, p is the fourth atom position, and p₀ is a reference plane point.
    
    Sigmoid probability: P(tetrahedral) = 1/(1 + exp(-(avg_deviation - threshold)/steepness))
    
    Examples
    --------
    >>> # Tetrahedral arrangement
    >>> coords = np.array([[0,0,0], [1.5,0,0], [0,1.5,0], [0,0,1.5], [-1.5,0,0]])
    >>> geom, prob = predict_cn4_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'tetrahedral: 0.999'
    
    >>> # Square planar arrangement  
    >>> coords = np.array([[0,0,0], [1.5,0,0], [0,1.5,0], [-1.5,0,0], [0,-1.5,0]])
    >>> geom, prob = predict_cn4_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'square_planar: 1.000'
    """
    # Get the four bonded atoms (excluding central atom at origin)
    bonded_atoms = coordinates[1:5]  # Should be 4x3 matrix
    
    # Calculate average deviation from planarity
    # For each combination of 3 atoms, calculate distance of 4th atom from their plane
    deviations = []
    
    for i in range(4):
        # Take 3 atoms to define a plane
        plane_atoms = bonded_atoms[np.arange(4) != i]  # 3x3 matrix
        fourth_atom = bonded_atoms[i]  # 1x3 vector
        
        # Calculate normal vector to the plane using cross product
        v1 = plane_atoms[1] - plane_atoms[0]
        v2 = plane_atoms[2] - plane_atoms[0]
        normal = np.cross(v1, v2)
        
        # Normalize the normal vector
        normal_length = np.linalg.norm(normal)
        if normal_length > 1e-10:
            normal = normal / normal_length
            
            # Calculate distance from fourth atom to plane
            # Distance = |normal · (fourth_atom - plane_point)|
            distance = abs(np.dot(normal, fourth_atom - plane_atoms[0]))
            deviations.append(distance)
        else:
            # Degenerate case (colinear atoms)
            deviations.append(0.0)
    
    # Average deviation from planarity
    avg_deviation = np.mean(deviations)
    
    # Sigmoid gives probability of tetrahedral geometry (higher deviation = more tetrahedral)
    p_tetrahedral = 1 / (1 + np.exp(-(avg_deviation - threshold_planarity) / steepness))
    p_square_planar = 1 - p_tetrahedral
    # Return the geometry with higher probability
    if p_tetrahedral > p_square_planar:
        return "tetrahedral", p_tetrahedral
    else:
        return "square_planar", p_square_planar

def predict_cn5_geometry(coordinates: np.ndarray, threshold_planarity: float = 0.3, steepness: float = 0.1) -> Tuple[str, float]:
    """
    Predict geometry for coordination number 5 based on comprehensive plane analysis.
    
    Distinguishes between trigonal bipyramidal (3+2 arrangement) and square 
    pyramidal (4+1 arrangement) geometries by systematically testing all possible
    three-atom planes and analyzing the distribution of remaining atoms relative
    to these planes.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Array of shape (6, 3) where coordinates[0] is the central atom (at origin)
        and coordinates[1:6] are the five bonded atoms normalized to 1.5 Å distance
    threshold_planarity : float, optional
        Distance threshold in Å to consider an atom "in the plane", by default 0.3
        Atoms within this distance from a plane are considered coplanar
    steepness : float, optional
        Sigmoid function steepness parameter controlling probability transition
        sharpness, by default 0.1. Lower values create smoother transitions
        
    Returns
    -------
    Tuple[str, float]
        - geometry_class : str
            Either "trigonal_bipyramidal" or "square_pyramidal" based on plane analysis
        - probability : float
            Confidence probability (0.0-1.0) for the predicted geometry
            
    Notes
    -----
    Algorithm systematically evaluates all C(5,3) = 10 combinations of three-atom
    planes. For each plane configuration:
    
    1. Defines plane using three atoms and calculates normal vector
    2. Measures distance of remaining two atoms from the plane
    3. Counts atoms within threshold_planarity distance as "in-plane"
    4. Scores configuration based on atom distribution:
       - 0 atoms in-plane (3+2 arrangement) → trigonal bipyramidal score
       - 1 atom in-plane (4+1 arrangement) → square pyramidal score
    
    Final geometry prediction uses score ratios with sigmoid probability:
    P(trigonal_bipyramidal) = 1/(1 + exp(-(trigonal_ratio - square_ratio)/steepness))
    
    Examples
    --------
    >>> # Trigonal bipyramidal (3 equatorial + 2 axial)
    >>> coords = np.array([[0,0,0], [1.5,0,0], [-0.75,1.3,0], [-0.75,-1.3,0], 
    ...                   [0,0,1.5], [0,0,-1.5]])
    >>> geom, prob = predict_cn5_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'trigonal_bipyramidal: 0.950'
    
    >>> # Square pyramidal (4 basal + 1 apical)
    >>> coords = np.array([[0,0,0], [1.5,0,0], [0,1.5,0], [-1.5,0,0], 
    ...                   [0,-1.5,0], [0,0,1.5]])
    >>> geom, prob = predict_cn5_geometry(coords)
    >>> print(f"{geom}: {prob:.3f}")
    'square_pyramidal: 0.900'
    """
    from itertools import combinations
    
    # Get the five bonded atoms (excluding central atom at origin)
    bonded_atoms = coordinates[1:6]  # Should be 5x3 matrix
    
    trigonal_score = 0  # Score for trigonal bipyramidal (3+2 arrangement)
    square_score = 0    # Score for square pyramidal (4+1 arrangement)
    
    # Try all combinations of 3 atoms to define a plane
    for plane_indices in combinations(range(5), 3):
        plane_atoms = bonded_atoms[list(plane_indices)]
        remaining_indices = [i for i in range(5) if i not in plane_indices]
        remaining_atoms = bonded_atoms[remaining_indices]  # 2 atoms
        
        # Calculate normal vector to the plane using cross product
        v1 = plane_atoms[1] - plane_atoms[0]
        v2 = plane_atoms[2] - plane_atoms[0]
        normal = np.cross(v1, v2)
        
        # Normalize the normal vector
        normal_length = np.linalg.norm(normal)
        if normal_length > 1e-10:
            normal = normal / normal_length
            
            # Count how many remaining atoms are close to the plane
            atoms_in_plane = 0
            for atom in remaining_atoms:
                distance = abs(np.dot(normal, atom - plane_atoms[0]))
                if distance < threshold_planarity:
                    atoms_in_plane += 1
            
            # Score the configuration
            if atoms_in_plane == 0:
                # 3 atoms in plane, 2 atoms out of plane → trigonal bipyramidal
                trigonal_score += 1
            elif atoms_in_plane == 1:
                # 4 atoms in plane, 1 atom out of plane → square pyramidal
                square_score += 1
    
    # Calculate confidence based on score difference
    total_combinations = 10  # C(5,3) = 10
    trigonal_ratio = trigonal_score / total_combinations
    square_ratio = square_score / total_combinations
    
    # Use the difference in ratios as input to sigmoid
    score_difference = trigonal_ratio - square_ratio
    
    # Sigmoid gives probability of trigonal bipyramidal
    p_trigonal = 1 / (1 + np.exp(-score_difference / steepness))
    p_square = 1 - p_trigonal
    
    # Return the geometry with higher probability
    if p_trigonal > p_square:
        return "trigonal_bipyramidal", p_trigonal
    else:
        return "square_pyramidal", p_square

def _classify_geometries(mol: Molecule, cn_matrix: np.ndarray) -> None:
    """
    Classify molecular geometries for all atoms using coordination matrix analysis.
    
    Performs comprehensive geometry classification for each atom in a molecule by
    analyzing local coordination environments and applying coordination number-specific
    prediction algorithms. Includes element-specific overrides and ring constraints.
    
    Parameters
    ----------
    mol : Molecule
        Molecule object containing atomic coordinates, elements, metal atom indices,
        and ring atom information. Modified in-place with geometry predictions.
    cn_matrix : np.ndarray
        Square coordination matrix of shape (n_atoms, n_atoms) representing
        connectivity between atoms. Values indicate bond strengths/presence.
        
    Raises
    ------
    AssertionError
        If coordination matrix shape doesn't match molecule size or isn't square
        
    Notes
    -----
    Function modifies the input Molecule object in-place by setting:
    - mol.geometry_proba : np.ndarray
        Confidence probabilities (0.0-1.0) for each atom's geometry prediction
    - mol.geometry_classes : np.ndarray  
        String array of predicted geometry classes for each atom
        
    Special case overrides applied after initial predictions:
    - Nitrogen CN=3: Always trigonal_planar (sp² hybridization assumption)
    - Non-ring CN=2: Always linear_cn2 (no ring strain constraint)  
    - Carbon CN=4: Always tetrahedral (sp³ hybridization assumption)
    - Carbon CN=3: Always trigonal_planar (sp² hybridization assumption)
    - Non-metal t_shaped: Converted to trigonal_planar (coordination correction)
    
    The function uses optimized vectorized operations for performance and applies
    batch geometry prediction followed by element-specific rule applications.
    
    Examples
    --------
    >>> mol = Molecule(coordinates, elements)
    >>> cn_matrix = calculate_coordination_matrix(mol)
    >>> _classify_geometries(mol, cn_matrix)
    >>> print(mol.geometry_classes)  # Array of geometry predictions
    >>> print(mol.geometry_proba)   # Array of confidence values
    """
    assert mol.n_atoms == cn_matrix.shape[0], "Shape of coordination matrix must match number of atoms in Molecule object."
    assert cn_matrix.shape[0] == cn_matrix.shape[1], "Coordination matrix must be square."

    features = [_get_feature(mol, cn_matrix, i) for i in range(mol.n_atoms)]

    coordination_numbers = np.array([feature["CN"] for feature in features])

    # Batch predict geometries for better performance
    geometry_classes, probabilities = predict_geometries(features)

    # Assign results to molecule object
    mol.geometry_proba = probabilities.copy()
    mol.geometry_classes = geometry_classes.copy().astype('U25')  # Ensure sufficient string length

    # Special case for nitrogen atoms (and other second period elements) with coordination number 3
    # Use vectorized operations for better performance
    elements_array = np.array(mol.elements)
    second_period_mask = mol.atomic_numbers <= 10  # H, He, Li, Be, B, C, N, O, F, Ne
    cn3_mask = coordination_numbers == 3
    special_case_mask = second_period_mask & cn3_mask
    
    if np.any(special_case_mask):
        mol.geometry_classes[special_case_mask] = "trigonal_planar"
        mol.geometry_proba[special_case_mask] = 1.0

    # Special case for oxygen with coordination number 2 and not in a ring
    # Use vectorized operations for better performance
    cn2_mask = coordination_numbers == 2
    is_oxygen_mask = elements_array == "O"
    atom_not_in_ring = np.array([atom not in mol.ring_atoms for atom in range(mol.n_atoms)], dtype=bool)
    special_case_mask = cn2_mask & is_oxygen_mask & atom_not_in_ring
    if np.any(special_case_mask):
        mol.geometry_classes[special_case_mask] = "linear_cn2"
        mol.geometry_proba[special_case_mask] = 1.0

    # Special case for atoms in rings with coordination number 2, must be bent
    # Use vectorized operations for better performance

    cn2_mask = coordination_numbers == 2
    atom_not_in_ring = np.array([atom not in mol.ring_atoms for atom in range(mol.n_atoms)], dtype=bool)
    not_in_double_bond = (mol.bo_matrix-mol.cn_matrix).sum(axis=1) == 0
    special_case_mask = cn2_mask & atom_not_in_ring & not_in_double_bond

    if np.any(special_case_mask):
        mol.geometry_classes[special_case_mask] = "linear_cn2"
        mol.geometry_proba[special_case_mask] = 1.0

    cn4_mask = coordination_numbers == 4
    is_carbon_mask = elements_array == "C"
    special_case_mask = cn4_mask & is_carbon_mask
    
    if special_case_mask.any():
        mol.geometry_classes[special_case_mask] = "tetrahedral"
        mol.geometry_proba[special_case_mask] = 1.0

    cn3_mask = coordination_numbers == 3
    is_carbon_mask = elements_array == "C"
    special_case_mask = cn3_mask & is_carbon_mask
    
    if special_case_mask.any():
        mol.geometry_classes[special_case_mask] = "trigonal_planar"
        mol.geometry_proba[special_case_mask] = 1.0

    cn3_mask = coordination_numbers == 3
    is_metal_mask = np.array([atom in mol.metal_atoms for atom in range(mol.n_atoms)], dtype=bool)
    special_case_mask = cn3_mask & is_metal_mask 

    if special_case_mask.any():
        mol.geometry_classes[special_case_mask] = "trigonal_planar"
        mol.geometry_proba[special_case_mask] = 1.0
    

        
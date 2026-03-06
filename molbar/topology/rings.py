"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import List, Set, Tuple
from molbar.molecule.molecule import Molecule


class RingDetection:

    def __init__(self, cn_matrix: np.ndarray, max_ring_size: int = 8):
        """
        Initialize ring detection with connectivity matrix.
        
        Args:
            cn_matrix: Connectivity matrix (n_atoms x n_atoms)  
            max_ring_size: Maximum ring size to consider
        """
        self.cn_matrix = cn_matrix.astype(bool)  # Convert to boolean for efficiency
        self.n_atoms = len(cn_matrix)
        self.max_ring_size = max_ring_size
        
        # Pre-compute neighbor lists for fast access
        self._build_neighbor_lists()
        
        # Initialize ring tracking arrays
        self.ring_sizes = np.full(self.n_atoms, np.inf)
        self._atom_rings: List[Set[int]] = [set() for _ in range(self.n_atoms)]
        
    def _build_neighbor_lists(self) -> None:
        """Build efficient neighbor lists from connectivity matrix."""
        # Use vectorized operations to build neighbor lists
        rows, cols = np.where(self.cn_matrix)
        
        # Group neighbors by atom index
        self.neighbors = [[] for _ in range(self.n_atoms)]
        for i, j in zip(rows, cols):
            if i != j:  # Exclude self-connections
                self.neighbors[i].append(j)
        
        # Convert to numpy arrays for faster access
        self.neighbors = [np.array(neighbors, dtype=np.int32) for neighbors in self.neighbors]

    def find_all_rings(self) -> List[np.ndarray]:
        """
        Find all rings in the molecular structure using efficient DFS.
        
        Returns:
            List of unique rings found in the structure
            List of atom indices that are part of any ring
        """
        rings = []

        # Use DFS to find all cycles efficiently
        for start_atom in range(self.n_atoms):
            # Find rings starting from this atom
            atom_ring = self._find_rings_dfs(start_atom)
            if len(atom_ring) > 0:
                rings.extend(atom_ring)

        # Remove duplicate rings and return sorted unique rings
        self.unique_rings = self._deduplicate_rings(rings)
        return self.unique_rings
    
    def _find_rings_dfs(self, start_atom: int) -> List[np.ndarray]:
        """
        Find rings using depth-first search from a starting atom.
        
        Args:
            start_atom: Starting atom index
            
        Returns:
            List of rings found from this starting atom
        """
        rings = []
        ring_sizes = []
        stack = [(start_atom, [start_atom], set([start_atom]))]
        if start_atom == 24:
            pass
        #print("____________________________________")
        while stack:
            current_atom, path, visited_path = stack.pop()
            if start_atom == 24:
                pass
                #print(np.array(path)+1)
            if len(path) > self.max_ring_size:
                continue
                
            for neighbor in self.neighbors[current_atom]:
                if neighbor == start_atom and len(path) >= 3:
                    ring = np.array(path, dtype=np.int32)
                    rings.append(ring)
                    ring_sizes.append(len(ring))     
                elif neighbor not in visited_path and len(path) < self.max_ring_size:
                    # Continue exploring
                    if start_atom == 24:
                        pass
                        #print("Exploring to neighbor:", neighbor+1)
                    new_path = path + [neighbor]
                    new_visited = visited_path | {neighbor}
                    stack.append((neighbor, new_path, new_visited))

        if ring_sizes:
            min_ring_size = min(ring_sizes)
            rings = [ring for ring, size in zip(rings, ring_sizes)  if size == min_ring_size]
        else:
            rings = []
        return rings
    
    
    def _deduplicate_rings(self, rings: List[np.ndarray]) -> List[np.ndarray]:
        """
        Remove duplicate rings efficiently.
        
        Args:
            rings: List of rings that may contain duplicates
            
        Returns:
            List of unique rings
        """
        if not rings:
            return []
            
        # Use frozenset of sorted atom indices as hash key for deduplication
        seen_rings = set()
        unique_rings = []
        
        for ring in rings:
            # Create canonical representation
            ring_key = frozenset(ring)
            
            if ring_key not in seen_rings:
                seen_rings.add(ring_key)
                unique_rings.append(np.array(ring))
        
        return unique_rings
    
    def get_ring_atoms(self) -> Set[int]:
        """Get set of all atoms that are part of rings."""
        if not hasattr(self, 'unique_rings'):
            self.find_all_rings()
        return set(np.concatenate(self.unique_rings)) if self.unique_rings else set()

def _find_metal_rings(cn_matrix: np.ndarray, metal_atoms: Set[int], 
                      organic_ring_atoms: Set[int]) -> Tuple[List[np.ndarray], Set[int]]:
    """
    Find rings involving metal atoms efficiently.
    
    Args:
        cn_matrix: Full connectivity matrix
        metal_atoms: Set of metal atom indices
        organic_ring_atoms: Set of atoms already in organic rings
        
    Returns:
        Tuple of (metal_rings, all_ring_atoms, eta_complex)
    """
    if not metal_atoms:
        return [], organic_ring_atoms
    
    # Create ring detection instance for metal-containing structure
    ring_detector = RingDetection(cn_matrix)
    all_rings = ring_detector.find_all_rings()
    # Filter rings that contain metals but not organic ring atoms
    metal_rings = []
    metal_ring_atoms = set()
    for ring in all_rings:
        if len(ring) > 3:
            ring_set = set(ring)
            # Check if ring contains metals and doesn't overlap with organic rings
            if (ring_set & metal_atoms and 
                not ring_set & organic_ring_atoms):
                metal_rings.append(ring)
                metal_ring_atoms.update(ring_set)
                

    # Combine all ring atoms
    all_ring_atoms = organic_ring_atoms | metal_ring_atoms
    
    return metal_rings, all_ring_atoms


def _find_organic_rings(organic_cn_matrix: np.ndarray) -> Tuple[List[np.ndarray], Set[int]]:
    """
    Find rings in organic (non-metal) structure efficiently.
    
    Args:
        organic_cn_matrix: Connectivity matrix with metals removed
        
    Returns:
        Tuple of (organic_rings, ring_atoms)
    """
    # Create ring detection instance for organic structure
    ring_detector = RingDetection(organic_cn_matrix)
    organic_rings = ring_detector.find_all_rings()
    ring_atoms = ring_detector.get_ring_atoms()
    return organic_rings, ring_atoms


def _update_rigidity_matrix_vectorized(mol: Molecule, rings: List[np.ndarray]) -> None:
    """
    Update rigidity matrix efficiently using vectorized operations.
    
    Args:
        mol: Molecule object with rigidity_matrix attribute
        rings: List of rings to add to rigidity matrix
    """
    for ring in rings:
        # Use advanced indexing for efficient matrix updates
        ring_indices = np.ix_(ring, ring)
        mol.rigidity_matrix[ring_indices] += (mol.cn_matrix[ring_indices] > 0.0).astype(int)

def _find_rings(mol: Molecule) -> None:
    """
    Find all rings in a molecule efficiently and update molecule attributes.
    
    Args:
        mol: Molecule object to analyze (modified in-place)
    """
    # Create organic connectivity matrix (metals set to zero)
    organic_cn_matrix = mol.cn_matrix.copy()
    if hasattr(mol, 'is_metal_matrix') and mol.is_metal_matrix is not None:
        organic_cn_matrix[mol.is_metal_matrix == 1] = 0
    
    # Find organic rings first
    organic_rings, organic_ring_atoms = _find_organic_rings(organic_cn_matrix)
    # Find metal rings if metals are present
    if hasattr(mol, 'metal_atoms') and len(mol.metal_atoms) > 0:
        metal_rings, all_ring_atoms = _find_metal_rings(
            mol.cn_matrix, 
            set(mol.metal_atoms), 
            organic_ring_atoms
        )
        mol.rings = organic_rings + metal_rings
        mol.ring_atoms = np.array(sorted(all_ring_atoms), dtype=np.int32)
    else:
        mol.rings = organic_rings   
        mol.ring_atoms = np.array(sorted(organic_ring_atoms), dtype=np.int32)
    
    # Calculate smallest ring size for each atom efficiently
    mol.ring_sizes = [len(ring) for ring in mol.rings]

    _find_connected_rings(mol)

    # Update rigidity matrix efficiently
    if hasattr(mol, 'rigidity_matrix'):
        _update_rigidity_matrix_vectorized(mol, mol.rings)


def _find_connected_rings(mol):
    """
    Find and update connected rings in the molecule.

    Args:
        mol: Molecule object with rings attribute
    """
    expanded = np.zeros((len(mol.rings), mol.n_atoms), dtype=bool)
    for i, ring in enumerate(mol.rings):
        expanded[i, ring] = 1
        liste = ring.tolist()
        for a in ring:
            expanded[i, list(mol.neighbors[a])] = 1
            liste.extend(mol.neighbors[a])
    expanded = expanded.astype(int)
    overlap = expanded @ expanded.T
    ii, jj = np.where(np.triu(overlap >= 8, k=1))
    for i, j in zip(ii, jj):
        ring_i = mol.rings[i]
        ring_j = mol.rings[j]
        idx = np.ix_(ring_i, ring_j)
        mol.rigidity_matrix[idx] += (mol.cn_matrix[idx] > 0.0).astype(int)
        idx = np.ix_(ring_j, ring_i)
        mol.rigidity_matrix[idx] += (mol.cn_matrix[idx] > 0.0).astype(int)
                       
    
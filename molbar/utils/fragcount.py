"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.

Molecular fragment counter utility for the Molbar package.

This module provides functionality to count molecular fragments in chemical structures
by analyzing connectivity using graph theory algorithms.
"""

from pathlib import Path
from typing import Dict, List, Set, Any, Optional
import numpy as np
from molbar.barcode import get_molbar_from_file


class FragmentCounter:
    """
    A class for counting molecular fragments in chemical structures.
    
    This class analyzes molecular connectivity by building adjacency matrices
    from bond information and using graph algorithms to identify connected
    components (molecular fragments).
    """
    
    def __init__(self, verbose: bool = False) -> None:
        """
        Initialize the FragmentCounter.
        
        Args:
            verbose: Whether to enable verbose output
        """
        self.verbose = verbose
        self._adjacency_matrix: Optional[np.ndarray] = None
        self._components: Optional[List[Set[int]]] = None
        self._molecular_data: Optional[Dict[str, Any]] = None
    
    def load_from_file(self, filename: str) -> None:
        """
        Load molecular data from a file.
        
        Args:
            filename: Path to the molecular structure file
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file cannot be processed
        """
        file_path = Path(filename)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {filename}")
        
        try:
            if self.verbose:
                print(f"Loading molecular data from: {filename}")
            
            molbar, data = get_molbar_from_file(filename, return_data=True, mode="topo")
            self._molecular_data = data
            
            # Get element count for verbose output
            elements = None
            if 'elements' in data:
                elements = data['elements']
            elif 'molecular_properties' in data:
                mol_props = data['molecular_properties']
                if 'elements' in mol_props:
                    elements = mol_props['elements']
            
            n_atoms = len(elements) if isinstance(elements, ( List, dict)) else 0
            
            if self.verbose:
                print(f"Loaded {n_atoms} atoms")
                
        except Exception as e:
            raise ValueError(f"Failed to load molecular data from {filename}: {e}")
    
    def load_from_data(self, molecular_data: Dict[str, Any]) -> None:
        """
        Load molecular data from a dictionary.
        
        Args:
            molecular_data: Dictionary containing molecular structure data
            
        Raises:
            ValueError: If the data is invalid
        """
        # Check if data has elements in either format
        elements = None
        if 'elements' in molecular_data:
            elements = molecular_data['elements']
        elif 'molecular_properties' in molecular_data:
            mol_props = molecular_data['molecular_properties']
            if 'elements' in mol_props:
                elements = mol_props['elements']
        
        if elements is None:
            raise ValueError("Missing 'elements' data in molecular_data")
        
        self._molecular_data = molecular_data.copy()
        
        # Get element count for verbose output
        n_atoms = len(elements) if isinstance(elements, ( List, dict)) else 0
        
        if self.verbose:
            print(f"Loaded {n_atoms} atoms from data")
    
    def _build_adjacency_matrix(self) -> np.ndarray:
        """
        Build an adjacency matrix from molecular bond data.
        
        Returns:
            Binary adjacency matrix representing molecular connectivity
            
        Raises:
            ValueError: If no molecular data is loaded or if data is invalid
        """
        if self._molecular_data is None:
            raise ValueError("No molecular data loaded. Call load_from_file() or load_from_data() first.")
        
        # Handle both old and new data formats
        elements = None
        if 'elements' in self._molecular_data:
            elements = self._molecular_data['elements']
        elif 'molecular_properties' in self._molecular_data:
            mol_props = self._molecular_data['molecular_properties']
            if 'elements' in mol_props:
                elements = mol_props['elements']
        
        if elements is None:
            raise ValueError("No elements found in molecular data")
        
        # Convert elements dict to list if needed
        if isinstance(elements, dict):
            n_atoms = len(elements)
            elements_list = [elements[i+1] for i in range(n_atoms)]  # Convert 1-indexed dict to list
        else:
            elements_list = elements
            n_atoms = len(elements_list)
        
        if n_atoms == 0:
            raise ValueError("No atoms found in molecular data")
        
        # Initialize adjacency matrix
        adjacency_matrix = np.zeros((n_atoms, n_atoms), dtype=np.float64)
        
        # Get bonds from topological analysis
        bonds = []
        if 'topological_analysis' in self._molecular_data:
            topo_analysis = self._molecular_data['topological_analysis']
            bonds = topo_analysis.get('bonds', [])
        elif 'bonds' in self._molecular_data:
            bonds = self._molecular_data['bonds']
        
        # Also check for separate bond types (old format)
        if not bonds:
            bond_types = ['single_bonds', 'double_bonds', 'triple_bonds']
            for bond_type in bond_types:
                if bond_type in self._molecular_data:
                    bonds.extend(self._molecular_data[bond_type])
        
        total_bonds = 0
        for bond in bonds:
            if len(bond) != 2:
                continue
            
            # Convert from 1-indexed to 0-indexed
            atom1, atom2 = bond[0] - 1, bond[1] - 1
            
            # Validate bond indices
            if not (0 <= atom1 < n_atoms and 0 <= atom2 < n_atoms):
                if self.verbose:
                    print(f"Warning: Invalid bond indices ({atom1+1}, {atom2+1}) for {n_atoms} atoms")
                continue
            
            # Add symmetric bond
            adjacency_matrix[atom1, atom2] = 1.0
            adjacency_matrix[atom2, atom1] = 1.0
            total_bonds += 1
        
        if self.verbose:
            print(f"Built adjacency matrix with {total_bonds} bonds")
        
        self._adjacency_matrix = adjacency_matrix
        return adjacency_matrix
    
    def _find_connected_components(self, adjacency_matrix: Optional[np.ndarray] = None) -> List[Set[int]]:
        """
        Find connected components in the molecular graph.
        
        Uses depth-first search to identify connected components without NetworkX dependency.
        
        Args:
            adjacency_matrix: Binary adjacency matrix. If None, uses the stored matrix.
            
        Returns:
            List of sets, where each set contains the indices of atoms in a connected component
            
        Raises:
            ValueError: If no adjacency matrix is available
        """
        if adjacency_matrix is None:
            if self._adjacency_matrix is None:
                raise ValueError("No adjacency matrix available. Call _build_adjacency_matrix() first.")
            adjacency_matrix = self._adjacency_matrix
        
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
        
        # Find all connected components
        for node in range(n_nodes):
            if not visited[node]:
                component = set()
                dfs(node, component)
                if component:  # Only add non-empty components
                    components.append(component)
        
        self._components = components
        return components
    
    def count_fragments(self) -> int:
        """
        Count the number of molecular fragments.
        
        Returns:
            Number of disconnected molecular fragments
            
        Raises:
            ValueError: If no molecular data is loaded
        """
        if self._molecular_data is None:
            raise ValueError("No molecular data loaded")
        
        # Build adjacency matrix and find components
        self._build_adjacency_matrix()
        components = self._find_connected_components()
        
        n_fragments = len(components)
        
        if self.verbose:
            print(f"Found {n_fragments} molecular fragments")
            for i, component in enumerate(components, 1):
                print(f"  Fragment {i}: {len(component)} atoms (indices: {sorted(component)})")
        
        return n_fragments
    
    def get_fragment_details(self) -> List[Dict[str, Any]]:
        """
        Get detailed information about each molecular fragment.
        
        Returns:
            List of dictionaries containing fragment information
            
        Raises:
            ValueError: If fragments haven't been analyzed yet
        """
        if self._components is None:
            raise ValueError("Fragments not analyzed yet. Call count_fragments() first.")
        
        if self._molecular_data is None:
            raise ValueError("No molecular data loaded")
        
        # Handle both old and new data formats
        elements = None
        if 'elements' in self._molecular_data:
            elements = self._molecular_data['elements']
        elif 'molecular_properties' in self._molecular_data:
            mol_props = self._molecular_data['molecular_properties']
            if 'elements' in mol_props:
                elements = mol_props['elements']
        
        if elements is None:
            raise ValueError("No elements found in molecular data")
        
        # Convert elements dict to list if needed
        if isinstance(elements, dict):
            elements_list = [elements[i+1] for i in range(len(elements))]  # Convert 1-indexed dict to list
        else:
            elements_list = elements
        
        fragments = []
        
        for i, component in enumerate(self._components):
            fragment_elements = [elements_list[idx] for idx in sorted(component)]
            fragments.append({
                'fragment_id': i + 1,
                'atom_indices': sorted(component),
                'atom_count': len(component),
                'elements': fragment_elements,
                'element_counts': self._count_elements(fragment_elements)
            })
        
        return fragments
    
    def _count_elements(self, elements: List[str]) -> Dict[str, int]:
        """Count occurrences of each element."""
        counts = {}
        for element in elements:
            counts[element] = counts.get(element, 0) + 1
        return counts
    
    def get_adjacency_matrix(self) -> Optional[np.ndarray]:
        """
        Get the adjacency matrix.
        
        Returns:
            Copy of the adjacency matrix or None if not built yet
        """
        if self._adjacency_matrix is None:
            return None
        return self._adjacency_matrix.copy()
    
    def reset(self) -> None:
        """Reset the FragmentCounter to initial state."""
        self._adjacency_matrix = None
        self._components = None
        self._molecular_data = None


def find_connected_components(adjacency_matrix: np.ndarray) -> List[Set[int]]:
    """
    Standalone function to find connected components in an adjacency matrix.
    
    Args:
        adjacency_matrix: Binary adjacency matrix where 1 indicates an edge
        
    Returns:
        List of sets, where each set contains the indices of nodes in a connected component
        
    Raises:
        ValueError: If the adjacency matrix is invalid
    """
    if not isinstance(adjacency_matrix, np.ndarray):
        raise ValueError("Adjacency matrix must be a numpy array")
    
    if len(adjacency_matrix.shape) != 2:
        raise ValueError("Adjacency matrix must be 2-dimensional")
    
    if adjacency_matrix.shape[0] != adjacency_matrix.shape[1]:
        raise ValueError("Adjacency matrix must be square")
    
    counter = FragmentCounter()
    return counter._find_connected_components(adjacency_matrix)

def main() -> None:
    """
    Main function that is called when the script is executed via fragcount.
    
    Provides command-line interface for counting molecular fragments.
    """
    import argparse
    import sys
    
    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Helper script to count number of molecular fragments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  fragcount molecule.xyz          # Count fragments in XYZ file
  fragcount --verbose data.mol    # Count with detailed output
        """
    )
    
    # Add arguments
    parser.add_argument(
        "file", 
        type=str, 
        help="Input molecular structure file"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Enable verbose output"
    )
    parser.add_argument(
        "--details", 
        action="store_true", 
        help="Show detailed fragment information"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    try:
        # Create fragment counter
        counter = FragmentCounter(verbose=args.verbose)
        
        # Load molecular data
        counter.load_from_file(args.file)
        
        # Count fragments
        n_fragments = counter.count_fragments()
        
        if args.details:
            # Show detailed fragment information
            details = counter.get_fragment_details()
            print(f"\nTotal fragments: {n_fragments}")
            print("\nFragment details:")
            for fragment in details:
                print(f"  Fragment {fragment['fragment_id']}: "
                      f"{fragment['atom_count']} atoms, "
                      f"elements: {fragment['element_counts']}")
        else:
            # Simple output for backwards compatibility
            print(n_fragments)
            
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()


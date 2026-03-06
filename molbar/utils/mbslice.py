"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import numpy as np
import ase.io
from ase import Atoms

from molbar.molecule.molecule import Molecule
from molbar.topology.topology import _define_coordination
from molbar.barcode import get_molbar_from_coordinates

def get_connected_components(cn_matrix: np.ndarray) -> List[List[int]]:
    """
    
    
    Args:
        cn_matrix: Connectivity matrix
        
    Returns:
        List of ligand groups
    """
    n_atoms = cn_matrix.shape[0]
    
    # Remove central atom (index 0) connections
    modified_matrix = cn_matrix.copy().astype(bool)
    
    # Find connected components using DFS
    visited = np.zeros(n_atoms, dtype=bool)
    fragments = []
    
    for start_atom in range(0, n_atoms):  # Skip central atom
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
            fragments.append(component)
    
    return fragments


class MolecularSlicer:
    """
    A comprehensive utility for molecular structure slicing and substructure analysis.
    
    This class provides functionality to extract specific atoms from molecular structures,
    analyze substructures, and compute MolBar identifiers for the extracted fragments.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the MolecularSlicer.
        
        Args:
            verbose: Enable verbose output for debugging and detailed information
        """
        self.verbose = verbose
        self.original_structure: Optional[Atoms] = None
        self.extracted_structure: Optional[Atoms] = None
        self.indices: Optional[np.ndarray] = None
        self.molbar_result: Optional[str] = None
        self.mode: str = "topo"
        self._reset()
    
    def _reset(self) -> None:
        """Reset the internal state of the slicer."""
        self.original_structure = None
        self.extracted_structure = None
        self.indices = None
        self.molbar_result = None
        
        if self.verbose:
            print("MolecularSlicer state reset")
    
    def load_structure(self, filename: Union[str, Path]) -> Atoms:
        """
        Load a molecular structure from file.
        
        Args:
            filename: Path to the structure file (XYZ, CIF, etc.)
            
        Returns:
            The loaded ASE Atoms object
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file cannot be read or is invalid
        """
        try:
            filename = Path(filename)
            if not filename.exists():
                raise FileNotFoundError(f"Structure file not found: {filename}")
            
            self.original_structure = ase.io.read(str(filename))
            coordinates = self.original_structure.positions
            atomic_numbers = self.original_structure.numbers
            self.molecule = Molecule(coordinates=coordinates, elements=atomic_numbers)
            
            if self.verbose:
                print(f"Loaded structure from {filename}")
                print(f"Number of atoms: {len(self.original_structure)}")
                print(f"Chemical formula: {self.original_structure.get_chemical_formula()}")
            
            return self.original_structure
            
        except Exception as e:
            if isinstance(e, FileNotFoundError):
                raise
            raise ValueError(f"Failed to load structure from {filename}: {e}")
    
    def validate_indices(self, indices: List[int]) -> np.ndarray:
        """
        Validate and convert atomic indices.
        
        Args:
            indices: List of atomic indices (1-based)
            
        Returns:
            Validated indices as numpy array (0-based)
            
        Raises:
            ValueError: If indices are invalid
        """
        if not indices:
            raise ValueError("No indices provided")
        
        if self.original_structure is None:
            raise ValueError("No structure loaded")
        
        # Convert to numpy array and make 0-based
        indices_array = np.array(indices) - 1
        
        # Check for negative indices (from 1-based conversion)
        if np.any(indices_array < 0):
            invalid = np.where(indices_array < 0)[0]
            raise ValueError(f"Invalid indices (must be >= 1): {np.array(indices)[invalid] + 1}")
        
        # Check for out-of-range indices
        n_atoms = len(self.original_structure)
        if np.any(indices_array >= n_atoms):
            invalid = np.where(indices_array >= n_atoms)[0]
            raise ValueError(f"Indices out of range (max {n_atoms}): {np.array(indices)[invalid] + 1}")
        
        # Check for duplicate indices
        if len(set(indices_array)) != len(indices_array):
            raise ValueError("Duplicate indices found")
        
        if self.verbose:
            print(f"Validated {len(indices_array)} indices: {indices}")
        
        return indices_array
    
    def extract_atoms(self, indices: Union[List[int], np.ndarray]) -> Atoms:
        """
        Extract specified atoms from the loaded structure.
        
        Args:
            indices: List of atomic indices (1-based) to extract
            
        Returns:
            ASE Atoms object containing only the specified atoms
            
        Raises:
            ValueError: If no structure is loaded or indices are invalid
        """
        if self.original_structure is None:
            raise ValueError("No structure loaded")
        
        # Convert and validate indices
        if isinstance(indices, list):
            self.indices = self.validate_indices(indices)
        else:
            self.indices = indices
        # Extract atoms
        self.extracted_structure = self.original_structure[self.indices-1]
        if self.verbose:
            print(f"Extracted {len(self.extracted_structure)} atoms")
            print(f"Extracted formula: {self.extracted_structure.get_chemical_formula()}")
        
        return self.extracted_structure
    
    def compute_molbar(self, mode: str = "topo") -> str:
        """
        Compute MolBar identifier for the extracted structure.
        
        Args:
            mode: Calculation mode ("topo" for topology only, "mb" for full MolBar)
            
        Returns:
            MolBar identifier string
            
        Raises:
            ValueError: If no structure is extracted or mode is invalid
        """
        if self.extracted_structure is None:
            raise ValueError("No structure extracted")
        
        valid_modes = ["topo", "mb"]
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")
        
        self.mode = mode
        
        # Get coordinates and atomic numbers
        coordinates = self.extracted_structure.positions
        atomic_numbers = self.extracted_structure.numbers
        
        if self.verbose:
            print(f"Computing MolBar in '{mode}' mode")
            print(f"Coordinates shape: {coordinates.shape}")
            print(f"Atomic numbers: {atomic_numbers}")
        
        # Compute MolBar
        self.molbar_result = get_molbar_from_coordinates(coordinates, atomic_numbers, mode=mode)
        
        if self.verbose:
            print(f"MolBar result: {self.molbar_result}")
        
        return self.molbar_result
    
    def get_extraction_info(self) -> Dict[str, Any]:
        """
        Get detailed information about the extraction process.
        
        Returns:
            Dictionary containing extraction information
        """
        if self.original_structure is None:
            return {"status": "no_structure_loaded"}
        
        info = {
            "original_atoms": len(self.original_structure),
            "original_formula": self.original_structure.get_chemical_formula(),
            "indices_1based": self.indices + 1 if self.indices is not None else None,
            "indices_0based": self.indices,
            "extracted_atoms": len(self.extracted_structure) if self.extracted_structure else 0,
            "extracted_formula": self.extracted_structure.get_chemical_formula() if self.extracted_structure else None,
            "mode": self.mode,
            "molbar_result": self.molbar_result
        }
        
        return info
    
    def save_extracted_structure(self, output_path: Union[str, Path], format: str = "xyz") -> None:
        """
        Save the extracted structure to file.
        
        Args:
            output_path: Path for the output file
            format: Output format (xyz, cif, etc.)
            
        Raises:
            ValueError: If no structure is extracted
        """
        if self.extracted_structure is None:
            raise ValueError("No structure extracted")
        
        output_path = Path(output_path)
        
        try:
            ase.io.write(str(output_path), self.extracted_structure, format=format)
            
            if self.verbose:
                print(f"Saved extracted structure to {output_path} (format: {format})")
                
        except Exception as e:
            raise ValueError(f"Failed to save structure: {e}")
    
    def slice_and_compute(self, filename: Union[str, Path], indices: List[int], 
                         mode: str = "topo") -> str:
        """
        Convenience method to perform full slicing and computation in one call.
        
        Args:
            filename: Path to the structure file
            indices: List of atomic indices (1-based) to extract
            mode: Calculation mode ("topo" or "mb")
            
        Returns:
            MolBar identifier string
        """
        self.load_structure(filename)
        self.extract_atoms(indices)
        return self.compute_molbar(mode)
    
    def analyze_substructures(self, filename: Union[str, Path], 
                            index_groups: List[List[int]], 
                            mode: str = "topo") -> Dict[str, str]:
        """
        Analyze multiple substructures from the same molecule.
        
        Args:
            filename: Path to the structure file
            index_groups: List of index lists, each defining a substructure
            mode: Calculation mode ("topo" or "mb")
            
        Returns:
            Dictionary mapping group description to MolBar identifier
        """
        self.load_structure(filename)
        results = {}
        
        for i, indices in enumerate(index_groups):
            if self.verbose:
                print(f"\nAnalyzing substructure {i+1}/{len(index_groups)}")
            
            self.extract_atoms(indices)
            molbar = self.compute_molbar(mode)
            
            group_key = f"group_{i+1}_indices_{'-'.join(map(str, indices))}"
            results[group_key] = molbar
            
            if self.verbose:
                print(f"Group {i+1} MolBar: {molbar}")
        
        return results
    
    def get_atom_environment(self, center_index: int, radius: float) -> List[int]:
        """
        Get atoms within a specified radius of a center atom.
        
        Args:
            center_index: Index of the center atom (1-based)
            radius: Radius in Angstroms
            
        Returns:
            List of atomic indices (1-based) within the radius
        """
        if self.original_structure is None:
            raise ValueError("No structure loaded")
        
        center_idx_0based = center_index - 1
        if center_idx_0based >= len(self.original_structure):
            raise ValueError(f"Center index {center_index} out of range")
        
        center_pos = self.original_structure.positions[center_idx_0based]
        all_positions = self.original_structure.positions
        
        # Calculate distances
        distances = np.linalg.norm(all_positions - center_pos, axis=1)
        
        # Find atoms within radius
        within_radius = np.where(distances <= radius)[0]
        
        if self.verbose:
            print(f"Found {len(within_radius)} atoms within {radius} Å of atom {center_index}")
        
        return (within_radius + 1).tolist()  # Convert to 1-based
    
    def get_bonded_fragment(self, start_index: int, max_bonds: int = None) -> List[int]:
        """
        Get a connected fragment starting from a given atom.
        
        Args:
            start_index: Starting atom index (1-based)
            max_bonds: Maximum number of bonds to traverse (None for no limit)
            
        Returns:
            List of atomic indices (1-based) in the connected fragment
        """
        if self.original_structure is None:
            raise ValueError("No structure loaded")
        _define_coordination(self.molecule)
        A = self.molecule.cn_matrix
        fragments = get_connected_components(A)
        # Simple distance-based connectivity (could be enhanced with proper bond detection)
        start_idx_0based = start_index - 1
        assert start_idx_0based >= 0, "Start index must be >= 1"
        if start_idx_0based >= len(self.original_structure):
            raise ValueError(f"Start index {start_index} out of range")
        
        fragment = [start_idx_0based]
        for frag in fragments:
            if start_idx_0based in frag:
                fragment = frag
                break
        return (np.array(fragment) + 1).tolist()  # Convert to 1-based


def slice_structure_simple(filename: str, indices: List[int], mode: str = "topo") -> str:
    """
    Simple function interface for molecular slicing.
    
    Args:
        filename: Path to the structure file
        indices: List of atomic indices (1-based) to extract
        mode: Calculation mode ("topo" or "mb")
        
    Returns:
        MolBar identifier string
    """
    slicer = MolecularSlicer()
    return slicer.slice_and_compute(filename, indices, mode)


def main():
    """Command line interface for molecular slicing."""
    parser = argparse.ArgumentParser(
        description="Extract specified atomic indices from a molecular structure and compute the topology MolBar.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s structure.xyz -i 1 2 3 4          # Extract atoms 1-4
  %(prog)s structure.xyz -i 1 2 3 -m mb      # Extract atoms 1-3 with full MolBar
  %(prog)s structure.xyz -i 5 6 7 -v         # Extract atoms 5-7 with verbose output
  %(prog)s structure.xyz -e 1 3.0            # Extract environment within 3.0 Å of atom 1
  %(prog)s structure.xyz -f 1 2              # Extract connected fragment starting from atom 1
        """
    )
    
    parser.add_argument("filename", type=str, help="Input structure file (XYZ, CIF, etc.)")
    
    # Extraction options (mutually exclusive)
    extract_group = parser.add_mutually_exclusive_group(required=True)
    extract_group.add_argument("-i", "--indices", type=int, nargs="+", 
                             help="List of atomic indices (starting from one) to extract")
    extract_group.add_argument("-e", "--environment", nargs=2, metavar=("CENTER", "RADIUS"),
                             help="Extract environment: center atom index and radius in Angstroms")
    extract_group.add_argument("-f", "--fragment", nargs="*", metavar="START_INDEX",
                             help="Extract connected fragment starting from given atom(s)")
    
    parser.add_argument("-m", "--mode", type=str, choices=["mb", "topo"], default="topo",
                       help='Calculation mode: "topo" (topology only, default) or "mb" (full MolBar)')
    parser.add_argument("-v", "--verbose", action="store_true", 
                       help="Enable verbose output")
    parser.add_argument("-o", "--output", type=str, 
                       help="Save extracted structure to file")
    parser.add_argument("--format", type=str, default="xyz",
                       help="Output format for saved structure (default: xyz)")
    
    try:
        args = parser.parse_args()
        
        # Initialize slicer
        slicer = MolecularSlicer(verbose=args.verbose)
        
        # Load structure
        slicer.load_structure(args.filename)
        
        # Determine extraction method
        if args.indices:
            indices = args.indices
            slicer.extract_atoms(indices)
            
        elif args.environment:
            center_index = int(args.environment[0])
            radius = float(args.environment[1])
            indices = slicer.get_atom_environment(center_index, radius)
            if args.verbose:
                print(f"Environment indices: {indices}")
            slicer.extract_atoms(indices)
            
        elif args.fragment is not None:
            if len(args.fragment) == 0:
                parser.error("Fragment extraction requires at least one start index")
            start_indices = [int(idx) for idx in args.fragment]
            
            # Special case: -1 means extract all fragments
            if len(start_indices) == 1 and start_indices[0] == -1:
                _define_coordination(slicer.molecule)
                A = slicer.molecule.cn_matrix
                fragments = get_connected_components(A)
                if args.verbose:
                    print(f"Found {len(fragments)} fragments")
                
                # Save each fragment to a separate file
                for idx, fragment in enumerate(fragments):
                    fragment_indices = np.array(fragment) + 1  # Convert to 1-based
                    slicer.extract_atoms(fragment_indices)
                    output_file = f"fragment{idx}.xyz"
                    slicer.save_extracted_structure(output_file, args.format)
                    molbar_result = slicer.compute_molbar(args.mode)
                    if args.verbose:
                        print(f"Fragment {idx}: {len(fragment)} atoms, MolBar: {molbar_result}")
                    else:
                        print(f"Fragment {idx}: {output_file} - {molbar_result}")
                
                print(f"\nWrote {len(fragments)} fragment files")
                sys.exit(0)
            
            all_indices = set()
            for start_idx in start_indices:
                fragment_indices = slicer.get_bonded_fragment(start_idx)
                all_indices.update(fragment_indices)
            indices = sorted(list(all_indices))
            if args.verbose:
                print(f"Fragment indices: {indices}")
            slicer.extract_atoms(indices)
        
        # Compute MolBar
        molbar_result = slicer.compute_molbar(args.mode)
        
        # Output result
        print(molbar_result)
        
        # Save extracted structure if requested
        if args.output:
            slicer.save_extracted_structure(args.output, args.format)
        
        # Print extraction info if verbose
        if args.verbose:
            info = slicer.get_extraction_info()
            print("\nExtraction Summary:")
            print(f"Original structure: {info['original_atoms']} atoms ({info['original_formula']})")
            print(f"Extracted structure: {info['extracted_atoms']} atoms ({info['extracted_formula']})")
            print(f"Extraction indices: {info['indices_1based']}")
            print(f"Mode: {info['mode']}")
            print(f"MolBar result: {info['molbar_result']}")
        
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
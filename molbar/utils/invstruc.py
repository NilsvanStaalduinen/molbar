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
from typing import Optional, Dict, Any
import numpy as np

from molbar.molecule.molecule import Molecule
from molbar.utils.printer import Printer


class StructureInverter:
    """
    A class for inverting molecular structures to generate enantiomers.
    
    This class provides functionality to perform various types of coordinate
    transformations including simple inversion, reflection through planes,
    and custom transformation matrices.
    """
    
    def __init__(self, verbose: bool = False) -> None:
        """
        Initialize the StructureInverter.
        
        Args:
            verbose: Whether to enable verbose output
        """
        self.verbose = verbose
        self._original_molecule: Optional[Molecule] = None
        self._inverted_coordinates: Optional[np.ndarray] = None
        
    def load_molecule(self, filepath: str) -> None:
        """
        Load a molecular structure from file.
        
        Args:
            filepath: Path to the molecular structure file
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file cannot be processed
        """
        file_path = Path(filepath)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        try:
            if self.verbose:
                print(f"Loading molecular structure from: {filepath}")
            
            self._original_molecule = Molecule(filepath=filepath)
            
            if self.verbose:
                print(f"Loaded molecule with {len(self._original_molecule.elements)} atoms")
                
        except Exception as e:
            raise ValueError(f"Failed to load molecular structure from {filepath}: {e}")
    
    def invert_coordinates(self, 
                          method: str = "simple", 
                          plane: Optional[str] = None,
                          custom_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Invert molecular coordinates using specified method.
        
        Args:
            method: Inversion method ("simple", "plane", "custom")
            plane: Plane for reflection ("xy", "xz", "yz") if method is "plane"
            custom_matrix: Custom transformation matrix if method is "custom"
            
        Returns:
            Inverted coordinates as numpy array
            
        Raises:
            ValueError: If no molecule is loaded or method is invalid
        """
        if self._original_molecule is None:
            raise ValueError("No molecule loaded. Call load_molecule() first.")
        
        coordinates = self._original_molecule.coordinates
        
        if coordinates is None or len(coordinates) == 0:
            raise ValueError("No coordinates available in the loaded molecule")
        
        # Ensure coordinates are numpy array
        if not isinstance(coordinates, np.ndarray):
            coordinates = np.array(coordinates)
        
        if method == "simple":
            # Simple inversion: multiply all coordinates by -1
            inverted = -1.0 * coordinates
            
        elif method == "plane":
            if plane is None:
                raise ValueError("Plane must be specified for plane reflection method")
            
            inverted = coordinates.copy()
            
            if plane == "xy":
                # Reflect through xy-plane (invert z)
                inverted[:, 2] = -inverted[:, 2]
            elif plane == "xz":
                # Reflect through xz-plane (invert y)
                inverted[:, 1] = -inverted[:, 1]
            elif plane == "yz":
                # Reflect through yz-plane (invert x)
                inverted[:, 0] = -inverted[:, 0]
            else:
                raise ValueError(f"Invalid plane '{plane}'. Use 'xy', 'xz', or 'yz'")
                
        elif method == "custom":
            if custom_matrix is None:
                raise ValueError("Custom matrix must be provided for custom method")
            
            if custom_matrix.shape != (3, 3):
                raise ValueError("Custom matrix must be 3x3")
            
            # Apply custom transformation matrix to each coordinate
            inverted = np.array([custom_matrix @ coord for coord in coordinates])
            
        else:
            raise ValueError(f"Invalid method '{method}'. Use 'simple', 'plane', or 'custom'")
        
        self._inverted_coordinates = inverted
        
        if self.verbose:
            print(f"Applied {method} inversion to {len(coordinates)} atoms")
            if method == "plane":
                print(f"Reflected through {plane}-plane")
        
        return inverted
    
    def get_inverted_molecule_data(self) -> Dict[str, Any]:
        """
        Get data for the inverted molecule.
        
        Returns:
            Dictionary containing molecule data
            
        Raises:
            ValueError: If no inversion has been performed
        """
        if self._original_molecule is None:
            raise ValueError("No molecule loaded")
        
        if self._inverted_coordinates is None:
            raise ValueError("No inversion performed. Call invert_coordinates() first.")
        
        return {
            'elements': self._original_molecule.elements,
            'coordinates': self._inverted_coordinates,
            'n_atoms': len(self._original_molecule.elements)
        }
    
    def save_inverted_structure(self, 
                               output_path: Optional[str] = None,
                               energy: float = 0.0) -> str:
        """
        Save the inverted structure to a file.
        
        Args:
            output_path: Output file path. If None, generates from input path
            energy: Energy value to include in output
            
        Returns:
            Path of the saved file
            
        Raises:
            ValueError: If no inversion has been performed
        """
        if self._original_molecule is None:
            raise ValueError("No molecule loaded")
        
        if self._inverted_coordinates is None:
            raise ValueError("No inversion performed. Call invert_coordinates() first.")
        
        if output_path is None:
            # Generate output path from original molecule filepath
            if hasattr(self._original_molecule, 'filepath') and self._original_molecule.filepath:
                original_path = Path(self._original_molecule.filepath)
                output_path = str(original_path.parent / f"{original_path.stem}.xyz")
            else:
                raise ValueError("No output path specified and cannot determine from input")
        
        # Ensure output directory exists
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            printer = Printer(
                n_atoms=len(self._original_molecule.elements),
                energy=energy,
                coordinates=self._inverted_coordinates,
                elements=self._original_molecule.elements,
                path=output_path,
            )
            printer.print()
            
            if self.verbose:
                print(f"Saved inverted structure to: {output_path}")
            
            return output_path
            
        except Exception as e:
            raise ValueError(f"Failed to save inverted structure: {e}")
    

    def get_transformation_matrix(self, method: str, **kwargs) -> np.ndarray:
        """
        Get the transformation matrix for a given inversion method.
        
        Args:
            method: Inversion method
            **kwargs: Additional method-specific parameters
            
        Returns:
            3x3 transformation matrix
        """
        if method == "simple":
            return np.array([
                [-1, 0, 0],
                [0, -1, 0],
                [0, 0, -1]
            ], dtype=float)
        
        elif method == "plane":
            plane = kwargs.get("plane", "xy")
            
            if plane == "xy":
                return np.array([
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, -1]
                ], dtype=float)
            elif plane == "xz":
                return np.array([
                    [1, 0, 0],
                    [0, -1, 0],
                    [0, 0, 1]
                ], dtype=float)
            elif plane == "yz":
                return np.array([
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1]
                ], dtype=float)
            else:
                raise ValueError(f"Invalid plane: {plane}")
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def reset(self) -> None:
        """Reset the inverter to initial state."""
        self._original_molecule = None
        self._inverted_coordinates = None


def invert_structure_simple(filepath: str, 
                           output_path: Optional[str] = None,
                           energy: float = 0.0) -> str:
    """
    Simple function to invert a molecular structure.
    
    Args:
        filepath: Path to input molecular structure file
        output_path: Path for output file (optional)
        energy: Energy value to include in output
        
    Returns:
        Path of the output file
        
    Raises:
        FileNotFoundError: If input file doesn't exist
        ValueError: If structure cannot be processed
    """
    inverter = StructureInverter()
    inverter.load_molecule(filepath)
    inverter.invert_coordinates()
    return inverter.save_inverted_structure(output_path, energy)


def main() -> None:
    """
    Main function that is called when the script is executed via invstruc.
    
    Provides command-line interface for molecular structure inversion.
    """
    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Helper script to invert structures to yield enantiomers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  invstruc molecule.xyz                    # Simple inversion
  invstruc --method plane --plane xy mol.xyz  # Reflect through xy-plane
  invstruc --verbose --energy -123.45 mol.xyz # With energy and verbose output
  invstruc --output inverted.xyz mol.xyz   # Specify output file
        """
    )
    
    # Add arguments
    parser.add_argument(
        "file", 
        type=str, 
        help="Input molecular structure file"
    )
    parser.add_argument(
        "-o", "--output", 
        type=str, 
        help="Output file path (default: input_inverted.xyz)"
    )
    parser.add_argument(
        "-m", "--method", 
        choices=["simple", "plane"],
        default="simple",
        help="Inversion method (default: simple)"
    )
    parser.add_argument(
        "-p", "--plane",
        choices=["xy", "xz", "yz"],
        help="Reflection plane (required for plane method)"
    )
    parser.add_argument(
        "-e", "--energy",
        type=float,
        default=0.0,
        help="Energy value to include in output (default: 0.0)"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Enable verbose output"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate method-specific arguments
    if args.method == "plane" and args.plane is None:
        parser.error("--plane is required when using plane method")
    
    try:
        # Create structure inverter
        inverter = StructureInverter(verbose=args.verbose)
        
        # Load molecular structure
        inverter.load_molecule(args.file)
        
        # Apply inversion based on method
        if args.method == "simple":
            inverter.invert_coordinates(method="simple")
        elif args.method == "plane":
            inverter.invert_coordinates(method="plane", plane=args.plane)
        else:
            raise ValueError(f"Unsupported method: {args.method}")
        # Save inverted structure
        output_path = inverter.save_inverted_structure(
            output_path=args.output,
            energy=args.energy
        )
        
        if not args.verbose:
            print(output_path)
        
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

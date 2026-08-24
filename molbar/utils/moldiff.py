"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

Molecular Difference Analysis Tool

This module provides functionality to calculate differences between molecular barcodes
to determine structural similarity and identify molecular changes.
"""

import argparse
import sys
import numpy as np
from ase.io import read
from pathlib import Path
from typing import Union, Tuple, List, Optional
from molbar.barcode import get_molbar_from_coordinates


class MolBarDifferenceError(Exception):
    """Custom exception for MolBar difference calculation errors."""
    pass


def get_molbar_from_coordinates_moldiff(
    coordinates: np.ndarray, 
    atomic_numbers: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
) -> Union[str, Tuple[str, dict]]:
    """
    Generate a MolBar string from atomic coordinates and numbers, with error handling for difference analysis.
    
    Args:
        coordinates: N x 3 array of atomic coordinates
        atomic_numbers: Array of atomic numbers
        charge: Molecular charge (default: 0)
        multiplicity: Molecular multiplicity (default: 1)
    Returns:
        MolBar string, or tuple of (MolBar string, data dictionary) if return_data is True
    Raises:
        MolBarDifferenceError: If barcode generation fails
    """
    _, data = get_molbar_from_coordinates(
        coordinates, atomic_numbers, mode="mb", return_data=True
    )
    priorities = list(data.get("molecular_properties", {}).get("priorities", {}).values())
    coordinates_sorted = coordinates[np.argsort(priorities)]
    atomic_numbers_sorted = atomic_numbers[np.argsort(priorities)]
    return get_molbar_from_coordinates(
        coordinates_sorted, atomic_numbers_sorted, total_charge=charge, multiplicity=multiplicity, return_data=True
    )


def get_bonds_of_interest(data: dict) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Extract sterically hindered and amide bonds from molecular data.
    
    Args:
        data: Molecular data dictionary containing topological analysis
        
    Returns:
        Tuple of (steric_bonds, amide_bonds)
    """
    atomic_numbers = list(data["molecular_properties"]["atomic_numbers"].values())
    steric_bonds = data["topological_analysis"]["steric_bonds"]

    if steric_bonds is not None:
        steric_bonds = [[bond[0]-1, bond[1]-1] for bond, p in data["topological_analysis"]["steric_bonds"]]

    electronic_bonds = data["topological_analysis"]["electronic_bonds"]

    # Get high WBO amide bonds (C-N bonds with high bond order)
    amide_bonds = [
        (bond[0] - 1, bond[1] - 1)
        for bond, p in electronic_bonds
        if (atomic_numbers[bond[0] - 1] == 6 and atomic_numbers[bond[1] - 1] == 7) or
           (atomic_numbers[bond[0] - 1] == 7 and atomic_numbers[bond[1] - 1] == 6)
    ]
    
    return steric_bonds, amide_bonds

def compare_topography_from_data(data1: dict, data2: dict) -> Optional[str]:
    """Compare topographical features of two molecules using detailed molecular data.
    
    Args:
        data1: First molecule's data dictionary
        data2: Second molecule's data dictionary
        
    Returns:
        String describing the difference type, or None if no difference found
    """
    steric_bonds1, amide_bonds1 = get_bonds_of_interest(data1)
    steric_bonds2, amide_bonds2 = get_bonds_of_interest(data2)
    # Check if same steric bonds
    if not steric_bonds1 and steric_bonds2:
        return "Different Steric Bonds"
    elif steric_bonds1 and not steric_bonds2:
        return "Different Steric Bonds"
    elif steric_bonds1 and steric_bonds2 and set(tuple(sorted(bond)) for bond in steric_bonds1) != set(tuple(sorted(bond)) for bond in steric_bonds2):
        return "Different Steric Bonds"
    
    if not amide_bonds1 and amide_bonds2:
        return "Different Amide Bonds"
    elif amide_bonds1 and not amide_bonds2:
        return "Different Amide Bonds"
    elif set(tuple(sorted(bond)) for bond in amide_bonds1) != set(tuple(sorted(bond)) for bond in amide_bonds2):
        return "Different Amide Bonds"
    
    # Extract fragment information
    fragments1 = list(data1["fragment_analysis"]["fragment_data"].values())
    fragments2 = list(data2["fragment_analysis"]["fragment_data"].values())
    
    core_atoms1 = [(np.array(frag["atoms"])-1)[frag["core_indices"]] for frag in fragments1]
    core_atoms2 = [(np.array(frag["atoms"])-1)[frag["core_indices"]] for frag in fragments2]
    cm_matrices1 = [np.array(frag["coulomb_matrix"]) for frag in fragments1]
    cm_matrices2 = [np.array(frag["coulomb_matrix"]) for frag in fragments2]
    chirality_indices1 = [frag["chirality_index"] for frag in fragments1]
    chirality_indices2 = [frag["chirality_index"] for frag in fragments2]

    # Compare fragments with steric bonds
    for frag_idx in range(min(len(fragments1), len(fragments2))):
        if steric_bonds1:
            for st_bond1 in steric_bonds1:
                if st_bond1[0] in core_atoms1[frag_idx] and st_bond1[1] in core_atoms1[frag_idx]:
                    # Check chirality indices
                    if chirality_indices1[frag_idx] != chirality_indices2[frag_idx]:
                        return "Different Absolute Configuration (Atropisomer)"
                    # Check Coulomb matrix similarity
                    elif not np.allclose(cm_matrices1[frag_idx], cm_matrices2[frag_idx]):
                        return "Different Topography (Atropisomer)"
        if amide_bonds1:
            for am_bond1 in amide_bonds1:
                if am_bond1[0] in core_atoms1[frag_idx] and am_bond1[1] in core_atoms1[frag_idx]:
                    if not np.allclose(cm_matrices1[frag_idx], cm_matrices2[frag_idx]):
                        return "Different Topography (Amide Atropisomer)"
    return None

def parse_molbar(molbar_string: str) -> Tuple[str, str, str, str, List[float], List[float], List[float], List[float]]:
    """
    Parse a MolBar string into its components.
    
    Args:
        molbar_string: MolBar string in format "MolBar | version | formula | charge | topo | heavy_topo | topography | chirality"
        
    Returns:
        Tuple containing (version, formula, charge, type, topology_spectrum, heavy_topology_spectrum, topography_spectrum, chirality_spectrum)
        
    Raises:
        MolBarDifferenceError: If parsing fails
    """
    try:
        parts = [part.strip() for part in molbar_string.split("|")]
        
        if len(parts) != 9 or parts[0] != "MolBar":
            raise MolBarDifferenceError(f"Invalid MolBar format: expected 8 parts starting with 'MolBar', got {len(parts)} parts")
        
        molbar_type = parts[0]
        version = parts[1]
        formula = parts[2]
        charge = parts[3]
        multiplicity = parts[4]
        
        # Parse spectrum strings to float arrays
        topology_spectrum = [float(x) for x in parts[5].split()] if parts[5].strip() else []
        heavy_topology_spectrum = [float(x) for x in parts[6].split()] if parts[6].strip() else []
        topography_spectrum = [float(x) for x in parts[7].split()] if parts[7].strip() else []
        chirality_spectrum = [float(x) for x in parts[8].split()] if parts[8].strip() else []
        return version, formula, charge, multiplicity, molbar_type, topology_spectrum, heavy_topology_spectrum, topography_spectrum, chirality_spectrum
        
    except (ValueError, IndexError) as e:
        raise MolBarDifferenceError(f"Failed to parse MolBar string: {str(e)}")


def calculate_spectrum_difference(spectrum1: List[float], spectrum2: List[float]) -> List[float]:
    """
    Calculate the eigenvalue differences between two spectra.
    
    Args:
        spectrum1: First spectrum
        spectrum2: Second spectrum
        
    Returns:
        List of differences (spectrum1 - spectrum2). Spectra of unequal length
        are compared over their common prefix only, so an all-zero result does
        not by itself mean the two spectra are equal. Callers must compare the
        lengths separately; compare_molbars does so before reporting "Identical".
    """
    if len(spectrum1) == 0:
        return []

    return [a - b for a, b in zip(spectrum1, spectrum2)]


def compare_molbars(molbar1_string: str, molbar2_string: str, data1: dict = None, data2: dict = None) -> Tuple[str, str]:
    """
    Compare two MolBar strings and determine their differences.
    
    Args:
        molbar1_string: First MolBar string
        molbar2_string: Second MolBar string
        
    Returns:
        Tuple containing (comparison_result, spectrum_differences_string)
        
    Raises:
        MolBarDifferenceError: If comparison fails
    """
    try:
        # Parse both MolBars
        v1, f1, c1, m1, t1, topo1, heavy_topo1, topography1, chirality1 = parse_molbar(molbar1_string)
        v2, f2, c2, m2, t2, topo2, heavy_topo2, topography2, chirality2 = parse_molbar(molbar2_string)
        
        # Check if molecules are different at the most basic level
        if f1 != f2 or c1 != c2 or m1 != m2:
            return "Different Molecules", "Formula, charge or multiplicity mismatch"
        # Calculate differences for each spectrum
        topo_diff = calculate_spectrum_difference(topo1, topo2)
        heavy_topo_diff = calculate_spectrum_difference(heavy_topo1, heavy_topo2)
        topography_diff = calculate_spectrum_difference(topography1, topography2)
        chirality_diff = calculate_spectrum_difference(chirality1, chirality2)
        
        # Check if any spectrum has non-zero differences
        has_topo_diff = any(abs(x) > 0 for x in topo_diff)
        has_heavy_topo_diff = any(abs(x) > 0 for x in heavy_topo_diff)
        has_topography_diff = any(abs(x) > 0 for x in topography_diff)
        has_chirality_diff = any(abs(x) > 0 for x in chirality_diff)
        
        # Format spectrum differences as strings
        def format_spectrum(spectrum):
            if not spectrum:
                return "[]"
            return "[" + " ".join(f"{x:.0f}" for x in spectrum) + "]"
        
        diff_parts = []
        if topo_diff:
            diff_parts.append(f"Topology: {format_spectrum(topo_diff)}")
        if heavy_topo_diff:
            diff_parts.append(f"Heavy_Topology: {format_spectrum(heavy_topo_diff)}")
        if topography_diff:
            diff_parts.append(f"Topography: {format_spectrum(topography_diff)}")
        if chirality_diff:
            diff_parts.append(f"Chirality: {format_spectrum(chirality_diff)}")
        
        spectrum_diff_str = " | ".join(diff_parts)
        
        # Determine the type of difference.
        if has_topo_diff or has_heavy_topo_diff:
            return "Different Connectivity", spectrum_diff_str

        # The length checks come before the "Identical" verdict on purpose: the
        # spectrum differences above only cover the common prefix, so two spectra
        # of unequal length can compare all-zero and would otherwise be reported
        # as identical.
        if len(topo1) != len(topo2) or len(heavy_topo1) != len(heavy_topo2):
            return "Different number of atoms", spectrum_diff_str

        if len(chirality1) != len(chirality2):
            return "Different number of fragments", spectrum_diff_str

        if not (has_topography_diff or has_chirality_diff):
            return "Identical", spectrum_diff_str

        # Look into detailed data if provided
        if data1 is not None and data2 is not None:
            reason = compare_topography_from_data(data1, data2)
            if reason is not None:
                return reason, spectrum_diff_str
        if has_topography_diff:
            return "Different Topography", spectrum_diff_str
        
        if has_chirality_diff:
            return "Different Chirality", spectrum_diff_str
        
        return "Different", spectrum_diff_str
    except Exception as e:
        if isinstance(e, MolBarDifferenceError):
            raise
        else:
            raise MolBarDifferenceError(f"Error comparing MolBars: {str(e)}")


def compare_molecules_from_files(file1: Union[str, Path], file2: Union[str, Path]) -> Tuple[str, str]:
    """
    Compare two molecules from structure files.
    
    Args:
        file1: Path to first molecule file
        file2: Path to second molecule file
        
    Returns:
        Tuple containing (comparison_result, spectrum_differences_string)
        
    Raises:
        MolBarDifferenceError: If files cannot be processed
    """
    try:
        # Read first molecule
        try:
            atoms1 = read(str(file1))
            pos1 = atoms1.get_positions()
            atomic_numbers1 = atoms1.get_atomic_numbers()
        except Exception as e:
            raise MolBarDifferenceError(f"Failed to read file {file1}: {str(e)}")
        
        molbar1, data1 = get_molbar_from_coordinates_moldiff(pos1, atomic_numbers1)
        if molbar1 is None or len(molbar1.strip()) == 0:
            raise MolBarDifferenceError(f"Failed to generate barcode for {file1}")
        
        # Read second molecule
        try:
            atoms2 = read(str(file2))
            pos2 = atoms2.get_positions()
            atomic_numbers2 = atoms2.get_atomic_numbers()
        except Exception as e:
            raise MolBarDifferenceError(f"Failed to read file {file2}: {str(e)}")
        
        molbar2, data2 = get_molbar_from_coordinates_moldiff(pos2, atomic_numbers2)
        if molbar2 is None or len(molbar2.strip()) == 0:
            raise MolBarDifferenceError(f"Failed to generate barcode for {file2}")
        
        return compare_molbars(molbar1, molbar2, data1, data2)
        
    except MolBarDifferenceError:
        raise
    except Exception as e:
        raise MolBarDifferenceError(f"Error processing molecules: {str(e)}")


def compare_molecules_from_coordinates(
    coordinates1: np.ndarray, 
    atomic_numbers1: np.ndarray,
    coordinates2: np.ndarray, 
    atomic_numbers2: np.ndarray,
    charge1: int = 0,
    charge2: int = 0,
    multiplicity1: int = 1,
    multiplicity2: int = 1
) -> Tuple[str, str]:
    """
    Compare two molecules from their coordinates and atomic numbers.
    
    Args:
        coordinates1: First molecule's atomic coordinates (N x 3 array)
        atomic_numbers1: First molecule's atomic numbers
        coordinates2: Second molecule's atomic coordinates (M x 3 array)
        atomic_numbers2: Second molecule's atomic numbers
        charge1: Charge of first molecule (default: 0)
        charge2: Charge of second molecule (default: 0)
        multiplicity1: Multiplicity of first molecule (default: 1)
        multiplicity2: Multiplicity of second molecule (default: 1)
        
    Returns:
        Tuple containing (comparison_result, spectrum_differences_string)
        
    Raises:
        MolBarDifferenceError: If molecules cannot be processed
    """
    try:
        molbar1, data1 = get_molbar_from_coordinates_moldiff(
            coordinates1, atomic_numbers1, charge=charge1, multiplicity=multiplicity1
        )
        if molbar1 is None or len(molbar1.strip()) == 0:
            raise MolBarDifferenceError("Failed to generate barcode for first molecule")
        
        molbar2, data2 = get_molbar_from_coordinates_moldiff(
            coordinates2, atomic_numbers2, charge=charge2, multiplicity=multiplicity2
        )
        if molbar2 is None or len(molbar2.strip()) == 0:
            raise MolBarDifferenceError("Failed to generate barcode for second molecule")
        
        return compare_molbars(molbar1, molbar2, data1, data2)
        
    except Exception as e:
        if isinstance(e, MolBarDifferenceError):
            raise
        else:
            raise MolBarDifferenceError(f"Error processing molecules: {str(e)}")


def main():
    """Command-line interface for MolBar difference analysis."""
    parser = argparse.ArgumentParser(
        description="Calculate differences between molecular barcodes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s mol1.xyz mol2.xyz
  %(prog)s mol1.xyz mol2.xyz
  %(prog)s *.xyz --pairwise
        """
    )
    
    parser.add_argument(
        "files",
        nargs="+",
        help="Molecule structure files to compare"
    )
    
    parser.add_argument(
        "--pairwise", "-p",
        action="store_true",
        help="Compare all molecules pairwise (for >2 files)"
    )
    
    args = parser.parse_args()

    
    try:
        # Validate input files
        for file_path in args.files:
            if not Path(file_path).exists():
                print(f"❌ Error: File not found: {file_path}")
                sys.exit(1)
        
        # Handle different comparison modes
        if len(args.files) == 2 and not args.pairwise:
            # Simple two-molecule comparison
            result, spectrum_diff = compare_molecules_from_files(
                args.files[0], args.files[1]
            )
            print(f"{result}")
            print(f"MolBarDiff: {spectrum_diff}")
            
        elif len(args.files) > 2 or args.pairwise:
            # Multiple molecule pairwise comparison
            for i in range(len(args.files)):
                for j in range(i + 1, len(args.files)):
                    file1, file2 = args.files[i], args.files[j]
                    try:
                        result, spectrum_diff = compare_molecules_from_files(file1, file2)
                        print(f"{file1} vs {file2}: {result}")
                        print(f"MolBarDiff: {spectrum_diff}")
                    except MolBarDifferenceError as e:
                        print(f"{file1} vs {file2}: Error - {e}")
        else:
            print("Error: Need at least 2 files for comparison")
            sys.exit(1)
            
    except MolBarDifferenceError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f" Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

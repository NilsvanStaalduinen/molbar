"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
import os
from typing import Tuple, List

from molbar.barcode import get_molbars_from_coordinates
from molbar.utils.printer import Printer


class EnsembleSplitter:
    """
    A class for splitting molecular ensemble files into separate ensembles based on molecular barcodes.
    
    This tool analyzes collections of molecular conformers and groups them by structural similarity,
    identifying unique molecules and their enantiomers. It can parse XYZ files or work with
    coordinate arrays directly.
    
    Attributes:
        filename (Optional[str]): Input XYZ filename if provided
        list_of_coordinates (np.ndarray): Array of molecular coordinates
        list_of_elements (np.ndarray): Array of element symbols for each structure
        list_of_comments (Optional[np.ndarray]): Array of comment lines (may contain energies)
        molbars (Optional[np.ndarray]): Molecular barcodes for each structure
        unique_molbars (Optional[np.ndarray]): Unique molecular barcodes
        ordered_grouped_molecules (Optional[List[List[int]]]): Grouped molecule indices
        file_names (Optional[List[str]]): Output filenames for ensembles
    """

    def __init__(
        self, 
        filename: str = None, 
        list_of_coordinates: np.ndarray = None, 
        list_of_elements: np.ndarray = None
    ) -> None:
        """
        Initialize the EnsembleSplitter.
        
        Args:
            filename (str, optional): Path to XYZ file containing multiple structures
            list_of_coordinates (np.ndarray, optional): Array of coordinates (n_structures, n_atoms, 3)
            list_of_elements (np.ndarray, optional): Array of element symbols (n_structures, n_atoms)
            
        Raises:
            ValueError: If neither filename nor coordinates are provided, or if both are provided
            TypeError: If arguments have incorrect types
            ValueError: If coordinate and element arrays have mismatched lengths
        """
        # Validate input arguments
        if filename is None and list_of_coordinates is None:
            raise ValueError("Either a filename or a list of coordinates must be provided.")
        
        if filename is not None and list_of_coordinates is not None:
            raise ValueError("Cannot provide both filename and coordinate arrays. Choose one input method.")
        
        # Initialize attributes
        self.filename = filename
        self.molbars = None
        self.unique_molbars = None
        self.ordered_grouped_molecules = None
        self.file_names = None
        
        if filename is not None:
            if not isinstance(filename, str):
                raise TypeError("The filename must be a string.")
            if not os.path.isfile(filename):
                raise FileNotFoundError(f"File not found: {filename}")
            
            self.filename = filename
            self.list_of_coordinates, self.list_of_elements, self.list_of_comments = (
                self._parse_xyz_file(filename)
            )
        
        elif list_of_coordinates is not None:
            if list_of_elements is None:
                raise ValueError("If coordinates are provided, elements must also be provided.")
            
            if not isinstance(list_of_coordinates, np.ndarray):
                raise TypeError("Coordinates must be a numpy array.")
            if not isinstance(list_of_elements, np.ndarray):
                raise TypeError("Elements must be a numpy array.")
            
            if len(list_of_coordinates) != len(list_of_elements):
                raise ValueError(
                    f"Coordinate and element arrays must have same length. "
                    f"Got {len(list_of_coordinates)} vs {len(list_of_elements)}"
                )
            
            self.list_of_coordinates = list_of_coordinates
            self.list_of_elements = list_of_elements
            self.list_of_comments = None

    def split_ensemble(self, threads: int = 1, show_progress_bar: bool = False, topo: bool = False) -> None:
        """
        Split the ensemble into groups based on molecular barcodes.
        
        This method analyzes all structures, computes molecular barcodes, groups structures
        by similarity, identifies enantiomers, and orders them by energy.
        
        Args:
            threads (int): Number of threads for parallel processing. Defaults to 1.
            show_progress_bar (bool): Whether to display progress bar. Defaults to False.
            topo (bool): If True, use only topological features for barcodes. Defaults to False.
            
        Raises:
            RuntimeError: If molbar calculation fails
        """
        try:
            # Compute molecular barcodes
            self.molbars = self._compute_molbars(
                threads=threads, progress_bar=show_progress_bar, topo=topo
            )
            
            # Find unique barcodes
            self.unique_molbars = np.unique(self.molbars)
            
            # Order ensembles (identify enantiomers)
            ensemble_idxs = self._identify_enantiomers()
            
            # Group molecules by barcode
            ensembles_with_molID = self._group_by_barcode()
            
            # Calculate energies and sort
            ensembles_with_molID, boltzmann_averages = self._calculate_ensemble_energies(
                ensembles_with_molID
            )
            
            # Order by energy and create output files
            self._order_by_energy(ensemble_idxs, ensembles_with_molID, boltzmann_averages)
            
        except Exception as e:
            raise RuntimeError(f"Failed to split ensemble: {str(e)}") from e

    def _group_by_barcode(self) -> list:
        """
        Group molecules by their molecular barcodes.
        
        Returns:
            list: List of lists, where each sublist contains indices of molecules with the same barcode
        """
        groups = []
        for unique_molbar in self.unique_molbars:
            group = []
            for idx, molbar in enumerate(self.molbars):
                if molbar == unique_molbar:
                    group.append(idx)
            groups.append(group)
        return groups

    def _calculate_ensemble_energies(self, groups: list) -> Tuple:
        """
        Calculate Boltzmann averages for ensemble energies.
        
        Args:
            groups (list): List of molecule index groups
            
        Returns:
            Tuple: (sorted_groups, boltzmann_averages)
        """
        def _boltzmann_average(energies: List, temperature: float = 298.15) -> float:
            """Calculate Boltzmann-weighted average energy."""
            if not energies or any(e is None for e in energies):
                return 0.0
            
            k_B = 1.380649e-23  # Boltzmann constant in J/K
            min_energy = np.min(energies)
            boltzmann_factors = np.exp(
                -(np.array(energies) - min_energy) / (k_B * temperature)
            )
            partition_function = np.sum(boltzmann_factors)
            if partition_function == 0:
                return min_energy
            
            average_energy = (
                np.sum(np.array(energies) * boltzmann_factors) / partition_function
            )
            return average_energy

        def _is_float(value: str) -> bool:
            """Check if a string can be converted to float."""
            try:
                float(value)
                return True
            except (ValueError, TypeError):
                return False

        sorted_groups = []
        boltzmann_averages = []
        
        for idxs in groups:
            if self.list_of_comments is None:
                # No energy information available
                sorted_groups.append(np.array(idxs))
                boltzmann_averages.append(0.0)
                continue
                
            ensemble_comments = [self.list_of_comments[idx] for idx in idxs]
            energies = []
            
            # Extract energy from comment lines
            for comment in ensemble_comments:
                split_comment = comment.split()
                found_energy = False
                for word in split_comment:
                    if _is_float(word):
                        energies.append(float(word))
                        found_energy = True
                        break
                if not found_energy:
                    energies.append(None)
            
            # Sort by energy
            try:
                # Filter out None values for sorting
                valid_energies = [(i, e) for i, e in enumerate(energies) if e is not None]
                if valid_energies:
                    sorted_indices = sorted(valid_energies, key=lambda x: x[1])
                    new_idxs = np.array([idxs[i] for i, _ in sorted_indices])
                    energy_values = [e for _, e in sorted_indices]
                else:
                    new_idxs = np.array(idxs)
                    energy_values = [0.0]
                    
                sorted_groups.append(new_idxs)
                boltzmann_averages.append(_boltzmann_average(energy_values))
                
            except (ValueError, TypeError):
                # Fallback: no energy sorting
                sorted_groups.append(np.array(idxs))
                boltzmann_averages.append(0.0)
        
        return sorted_groups, boltzmann_averages

    def _order_by_energy(self, ensemble_idxs:  List, ensembles_with_molID:  List, boltzmann_averages: list) -> None:
        """
        Order ensembles by energy and prepare output files.
        
        Args:
            ensemble_idxs (list): Enantiomer groupings
            ensembles_with_molID (list): Grouped molecule indices
            boltzmann_averages (list): Calculated energies
        """
        ordered_grouped_molecules = []
        file_names = []
        
        # Calculate average energies for ensemble groups
        grouped_boltzman_averages = [
            np.mean([boltzmann_averages[idx] for idx in idx_group])
            for idx_group in ensemble_idxs
        ]
        
        # Sort by energy
        argsort_ensemble_idxs = np.argsort(grouped_boltzman_averages)
        
        for ensemble_idx in argsort_ensemble_idxs:
            group = ensemble_idxs[ensemble_idx]
            file_name = f"ensemble_{ensemble_idx+1}"
            
            # Add primary ensemble
            ordered_grouped_molecules.append(ensembles_with_molID[group[0]])
            file_names.append(file_name + ".xyz")
            
            # Add enantiomer if it exists
            if len(group) == 2:
                ordered_grouped_molecules.append(ensembles_with_molID[group[1]])
                file_names.append(file_name + "_enantiomer.xyz")
        
        self.ordered_grouped_molecules = ordered_grouped_molecules
        self.file_names = file_names

    def _compute_molbars(self, threads: int = 1, progress_bar: bool = False, topo: bool = False) -> np.ndarray:
        """
        Compute molecular barcodes for all structures.
        
        Args:
            threads (int): Number of threads for parallel processing
            progress_bar (bool): Whether to show progress bar
            topo (bool): Use topological features only
            
        Returns:
            np.ndarray: Array of molecular barcodes
        """
        mode = "topo" if topo else "mb"
        molbars = get_molbars_from_coordinates(
            self.list_of_coordinates,
            self.list_of_elements,
            threads=threads,
            progress=progress_bar,
            mode=mode,
        )
        return molbars

    def _identify_enantiomers(self) -> list:
        """
        Identify enantiomers based on molecular barcodes.
        
        Enantiomers have the same topography but opposite chirality spectrum.
        
        Returns:
            list: List of lists where each sublist contains indices of related molecules
        """
        splitted_molbars = [molbar.split("|") for molbar in self.unique_molbars]
        enantiomers = []
        single = []
        
        for i in range(len(self.unique_molbars)):
            if i in np.array(enantiomers).flatten():
                continue
                
            any_same_topography = False
            for j in range(i + 1, len(self.unique_molbars)):
                ith_topography = splitted_molbars[i][-2]
                jth_topography = splitted_molbars[j][-2]
                if ith_topography == jth_topography:
                    try:
                        ith_chirality = np.array(
                            [int(x) for x in splitted_molbars[i][-1].split()]
                        )
                        jth_chirality = np.array(
                            [int(x) for x in splitted_molbars[j][-1].split()]
                        )
                        # Check if j is the enantiomer of i (opposite chirality)
                        if np.all(ith_chirality == sorted(-jth_chirality)):
                            enantiomers.append([i, j])
                            any_same_topography = True
                    except (ValueError, IndexError):
                        # Skip if chirality parsing fails
                        continue
                        
            if not any_same_topography:
                single.append([i])
        
        return enantiomers + single

    def _parse_xyz_file(self, filename: str) -> Tuple:
        """
        Parse an XYZ file containing multiple molecular structures.
        
        Args:
            filename (str): Path to XYZ file
            
        Returns:
            Tuple: (coordinates, elements, comments) as numpy arrays
            
        Raises:
            ValueError: If file format is invalid
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"File not found: {filename}")
        
        try:
            with open(filename, 'r') as f:
                lines = f.read().strip().split('\n')
        except IOError as e:
            raise IOError(f"Could not read file {filename}: {e}")

        i = 0
        n_at = None
        elements_list = []
        coords_list = []
        comments_list = []

        while i < len(lines):
            # Skip empty lines
            if not lines[i].strip():
                i += 1
                continue
                
            try:
                # First line: number of atoms
                n = int(lines[i].strip())
                i += 1
                
                if n_at is None:
                    n_at = n
                elif n_at != n:
                    raise ValueError(f"Inconsistent number of atoms: expected {n_at}, got {n}")

                # Second line: comment
                if i >= len(lines):
                    raise ValueError("Unexpected end of file: missing comment line")
                comment = lines[i].strip()
                comments_list.append(comment)
                i += 1

                # Next n lines: coordinates
                frame_elements = []
                frame_coords = []
                for atom_idx in range(n):
                    if i >= len(lines):
                        raise ValueError(f"Unexpected end of file: missing atom {atom_idx + 1}")
                    
                    parts = lines[i].split()
                    if len(parts) < 4:
                        raise ValueError(f"Invalid atom line: {lines[i]}")
                    
                    element = parts[0]
                    try:
                        x, y, z = map(float, parts[1:4])
                    except ValueError:
                        raise ValueError(f"Invalid coordinates in line: {lines[i]}")
                    
                    frame_elements.append(element)
                    frame_coords.append([x, y, z])
                    i += 1

                elements_list.append(frame_elements)
                coords_list.append(frame_coords)
                
            except (ValueError, IndexError) as e:
                raise ValueError(f"Error parsing XYZ file at line {i + 1}: {e}")

        if not elements_list:
            raise ValueError("No valid structures found in XYZ file")

        # Convert to numpy arrays
        elements = np.array(elements_list, dtype=object)
        coordinates = np.array(coords_list, dtype=float)
        comments = np.array(comments_list, dtype=object)
        
        return coordinates, elements, comments

    def return_ensembles(self) -> list:
        """
        Return ensembles as structured data.
        
        Returns:
            list: List of ensembles, where each ensemble is a list of 
                  [coordinates, elements, comments] for each molecule
                  
        Raises:
            RuntimeError: If split_ensemble hasn't been called yet
        """
        if self.ordered_grouped_molecules is None:
            raise RuntimeError("Must call split_ensemble() before returning ensembles")
            
        list_of_ensembles = []
        for idxs in self.ordered_grouped_molecules:
            ensemble = []
            for idx in idxs:
                ensemble.append([
                    self.list_of_coordinates[idx],
                    self.list_of_elements[idx],
                    self.list_of_comments[idx] if self.list_of_comments is not None else ""
                ])
            list_of_ensembles.append(ensemble)
        return list_of_ensembles

    def print_ensembles(self, target_directory: str) -> None:
        """
        Write ensembles to separate XYZ files.
        
        Args:
            target_directory (str): Directory to write ensemble files
            
        Raises:
            RuntimeError: If split_ensemble hasn't been called yet
            OSError: If directory creation fails
        """
        if self.ordered_grouped_molecules is None or self.file_names is None:
            raise RuntimeError("Must call split_ensemble() before printing ensembles")

        # Create target directory
        try:
            os.makedirs(target_directory, exist_ok=True)
        except OSError as e:
            raise OSError(f"Could not create directory {target_directory}: {e}")

        for idxs, filename in zip(self.ordered_grouped_molecules, self.file_names):
            full_path = os.path.join(target_directory, filename)
            
            # Remove existing file
            if os.path.isfile(full_path):
                try:
                    os.remove(full_path)
                except OSError as e:
                    raise OSError(f"Could not remove existing file {full_path}: {e}")

            # Write molecules to file
            for idx in idxs:
                try:
                    comment = self.list_of_comments[idx] if self.list_of_comments is not None else ""
                    # Extract float energy from comment if possible
                    split_comment = comment.split()
                    comment = ""
                    for word in split_comment:
                        try:
                            energy = float(word)
                            comment = f"{energy}"
                            break
                        except (ValueError, TypeError):
                            continue
                    Printer(
                        n_atoms=len(self.list_of_coordinates[idx]),
                        energy=comment,
                        coordinates=self.list_of_coordinates[idx],
                        elements=self.list_of_elements[idx],
                        path=full_path,
                        update=True,
                    ).print()
                except Exception as e:
                    raise RuntimeError(f"Error writing molecule {idx} to {full_path}: {e}")

    def get_statistics(self) -> dict:
        """
        Get statistics about the ensemble splitting.
        
        Returns:
            dict: Dictionary containing statistics
            
        Raises:
            RuntimeError: If split_ensemble hasn't been called yet
        """
        if self.ordered_grouped_molecules is None:
            raise RuntimeError("Must call split_ensemble() before getting statistics")
            
        n_total_structures = len(self.list_of_coordinates)
        n_unique_molbars = len(self.unique_molbars) if self.unique_molbars is not None else 0
        n_ensembles = len(self.ordered_grouped_molecules)
        
        ensemble_sizes = [len(idxs) for idxs in self.ordered_grouped_molecules]
        
        enantiomer_pairs = sum(1 for filename in self.file_names if "enantiomer" in filename) if self.file_names else 0
        
        return {
            "total_structures": n_total_structures,
            "unique_barcodes": n_unique_molbars,
            "output_ensembles": n_ensembles,
            "enantiomer_pairs": enantiomer_pairs,
            "ensemble_sizes": ensemble_sizes,
            "average_ensemble_size": np.mean(ensemble_sizes) if ensemble_sizes else 0,
            "max_ensemble_size": max(ensemble_sizes) if ensemble_sizes else 0,
            "min_ensemble_size": min(ensemble_sizes) if ensemble_sizes else 0
        }

    # Legacy method names for backward compatibility
    def group_molecules_into_ensembles(self) -> list:
        """Legacy method name. Use _group_by_barcode instead."""
        return self._group_by_barcode()
    
    def get_ensemble_energies(self, groups: list) -> Tuple:
        """Legacy method name. Use _calculate_ensemble_energies instead."""
        return self._calculate_ensemble_energies(groups)
    
    def order_ensembles(self) -> list:
        """Legacy method name. Use _identify_enantiomers instead."""
        return self._identify_enantiomers()
    
    def get_molbars(self, threads: int = 1, progress_bar: bool = False, topo: bool = False) -> np.ndarray:
        """Legacy method name. Use _compute_molbars instead."""
        return self._compute_molbars(threads, progress_bar, topo)
    
    def split_file_ensemble(self, filename: str) -> Tuple:
        """Legacy method name. Use _parse_xyz_file instead."""
        return self._parse_xyz_file(filename)


def main() -> None:
    """
    Main function for command-line interface.
    
    This function is called when the script is executed via the 'ensplit' command.
    It provides a command-line interface for splitting ensemble files.
    """
    import argparse
    import sys

    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Split molecular ensemble files into separate ensembles based on molecular barcodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ensplit molecules.xyz                    # Split with default settings
  ensplit molecules.xyz -T 4 -p            # Use 4 threads with progress bar
  ensplit molecules.xyz --topo             # Use only topological features
        """
    )

    # Add arguments
    parser.add_argument(
        "file", 
        type=str, 
        help="Input XYZ file containing multiple molecular structures"
    )
    parser.add_argument(
        "-T", "--threads", 
        type=int, 
        default=1, 
        help="Number of threads for parallel processing (default: 1)"
    )
    parser.add_argument(
        "-p", "--progress", 
        action="store_true", 
        help="Show progress bar during processing"
    )
    parser.add_argument(
        "--topo", 
        action="store_true", 
        help="Use only topological features for molecular barcodes"
    )
    parser.add_argument(
        "-o", "--output", 
        type=str, 
        help="Output directory (default: same as input file directory)"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Print detailed statistics"
    )

    # Parse arguments
    args = parser.parse_args()

    # Validate input file
    if not os.path.isfile(args.file):
        print(f"Error: Input file '{args.file}' not found.", file=sys.stderr)
        sys.exit(1)

    # Determine output directory
    if args.output:
        output_dir = args.output
    else:
        parent_dir = os.path.dirname(args.file)
        output_dir = parent_dir if parent_dir else "."

    try:
        # Create ensemble splitter
        if args.verbose:
            print(f"Loading ensemble from: {args.file}")
        
        es = EnsembleSplitter(filename=args.file)
        
        if args.verbose:
            print(f"Loaded {len(es.list_of_coordinates)} structures")
        
        # Split ensemble
        if args.verbose:
            print("Computing molecular barcodes and splitting ensemble...")
        
        es.split_ensemble(
            threads=args.threads, 
            show_progress_bar=args.progress, 
            topo=args.topo
        )
        
        # Print ensembles
        if args.verbose:
            print(f"Writing ensemble files to: {output_dir}")
        
        es.print_ensembles(output_dir)
        
        # Print statistics
        if args.verbose:
            stats = es.get_statistics()
            print("\nEnsemble splitting statistics:")
            print(f"  Total structures: {stats['total_structures']}")
            print(f"  Unique barcodes: {stats['unique_barcodes']}")
            print(f"  Output ensembles: {stats['output_ensembles']}")
            print(f"  Enantiomer pairs: {stats['enantiomer_pairs']}")
            print(f"  Average ensemble size: {stats['average_ensemble_size']:.1f}")
            print(f"  Size range: {stats['min_ensemble_size']} - {stats['max_ensemble_size']}")
        else:
            stats = es.get_statistics()
            print(f"Split {stats['total_structures']} structures into {stats['output_ensembles']} ensembles")
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Enhanced Molecule class for molecular structure representation and manipulation.

This module provides the core Molecule class that handles molecular structures,
including coordinates, elements, atomic properties, and various molecular
descriptors used throughout the MolBar package.
"""

import logging
import numbers
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from ase.io import read

from molbar.data.config import config

# Module logger
logger = logging.getLogger(__name__)

# Type aliases for better readability
CoordinateArray = np.ndarray
ElementArray = np.ndarray


class MoleculeError(Exception):
    """Base exception for Molecule class errors."""
    pass


class InvalidMoleculeError(MoleculeError):
    """Exception raised for invalid molecular structure data."""
    pass


class FileLoadError(MoleculeError):
    """Exception raised when molecular structure file cannot be loaded."""
    pass


class Molecule:
    """
    Enhanced molecular structure representation class.
    
    This class handles molecular structures with coordinates, elements, and atomic 
    properties. It supports loading from files or direct coordinate/element input,
    with comprehensive validation and atomic property calculation.
    
    Attributes:
        total_charge (int): Total molecular charge
        filepath (Optional[str]): Path to source file if loaded from file
        n_atoms (int): Number of atoms in the molecule
        coordinates (np.ndarray): Atomic coordinates with shape (n_atoms, 3)
        elements (np.ndarray): Element symbols for each atom
        atomic_numbers (np.ndarray): Atomic numbers for each atom
        masses (np.ndarray): Atomic masses for each atom
        rcov (np.ndarray): Covalent radii for each atom
        en_pauling (np.ndarray): Pauling electronegativity values
        is_metal (np.ndarray): Boolean array indicating metal atoms
        metal_atoms (np.ndarray): Indices of metal atoms
        rigidity_matrix (np.ndarray): Molecular rigidity matrix
        bo_matrix (np.ndarray): Bond order matrix
        
    Example:
        >>> # Load from file
        >>> mol = Molecule(filepath="molecule.xyz")
        >>> print(f"Molecule has {mol.n_atoms} atoms")
        
        >>> # Create from coordinates
        >>> coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        >>> elements = ['C', 'H']
        >>> mol = Molecule(coordinates=coords, elements=elements)
    """
    
    def __init__(
        self,
        filepath: Optional[str] = None,
        coordinates: Optional[Union[List[List[float]], np.ndarray]] = None,
        elements: Optional[Union[List[str], List[int], np.ndarray]] = None,
        total_charge: int = 0,
        multiplicity: int = 1,
        steric_thrs: float = 0.75,
        electronic_thrs: float = 0.66,
    ) -> None:
        """
        Initialize a Molecule object from file or direct input.
        
        Args:
            filepath: Path to molecular structure file (xyz, sdf, mol, etc.)
            coordinates: Atomic coordinates as list or numpy array (n_atoms, 3)
            elements: Element symbols or atomic numbers for each atom
            total_charge: Total molecular charge (default: 0)
            multiplicity: Spin multiplicity (default: 1)
            steric_thrs: Threshold for steric hindrance model (default: 0.75)
            electronic_thrs: Threshold for electronic bond order model (default: 0.66
            
        Raises:
            InvalidMoleculeError: If input parameters are invalid
            FileLoadError: If file cannot be loaded
            ValueError: If coordinates and elements have mismatched lengths
        """
        logger.debug("Initializing Molecule object")
        
        # Validate and set total charge
        self._validate_total_charge(total_charge)
        self.total_charge = total_charge
        self.multiplicity = multiplicity
        self.steric_thrs = steric_thrs
        self.electronic_thrs = electronic_thrs
        self.filepath = filepath
        
        # Initialize constraint lists
        self.bond_constraints = []
        self.angle_constraints = []
        self.dihedral_constraints = []
        self.input_dihedral = []
        self.fragments = {}
        
        # Determine input mode and load data
        if filepath is not None:
            logger.debug(f"Loading molecule from file: {filepath}")
            coordinates, elements = self._load_from_file(filepath)
        elif coordinates is not None and elements is not None:
            logger.debug("Creating molecule from coordinates and elements")
            coordinates, elements = self._validate_direct_input(coordinates, elements)
        else:
            raise InvalidMoleculeError(
                "Must provide either a filepath or both coordinates and elements"
            )
        
        # Set core molecular data
        self.n_atoms = len(elements)
        self.coordinates = coordinates
        self.elements = elements
        
        # Initialize matrices
        self.rigidity_matrix = np.zeros((self.n_atoms, self.n_atoms))
        self.bo_matrix = np.zeros((self.n_atoms, self.n_atoms))

        self.constraints = None
        
        # Load atomic properties from config
        self._get_atom_data()
        
        logger.debug(f"Successfully created molecule with {self.n_atoms} atoms")
    
    def _validate_total_charge(self, total_charge: Union[int, float]) -> None:
        """
        Validate the total molecular charge.
        
        Args:
            total_charge: Charge value to validate
            
        Raises:
            InvalidMoleculeError: If charge is not an integer
        """
        if not isinstance(total_charge, numbers.Integral):
            raise InvalidMoleculeError(
                f"Total charge must be an integer, got {type(total_charge).__name__}"
            )
    
    def _load_from_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load molecular structure from file using ASE.
        
        Args:
            filepath: Path to molecular structure file
            
        Returns:
            Tuple of (coordinates, elements) as numpy arrays
            
        Raises:
            FileLoadError: If file cannot be loaded or parsed
            InvalidMoleculeError: If file contains invalid molecular data
        """
        if not isinstance(filepath, str) or not filepath.strip():
            raise InvalidMoleculeError("Filepath must be a non-empty string")
        
        file_path = Path(filepath)
        if not file_path.exists():
            raise FileLoadError(f"Molecular structure file not found: {filepath}")
        
        if not file_path.is_file():
            raise FileLoadError(f"Path is not a file: {filepath}")
        
        try:
            logger.debug(f"Reading molecular structure from: {filepath}")
            molecule = read(filepath)
            
            # Extract atomic symbols and positions
            elements = molecule.get_chemical_symbols()
            coordinates = np.array(molecule.get_positions())
            
            if len(elements) == 0:
                raise InvalidMoleculeError(f"No atoms found in file: {filepath}")
            
            logger.debug(f"Loaded {len(elements)} atoms from file")
            return coordinates, np.array(elements)
            
        except Exception as e:
            if isinstance(e, (InvalidMoleculeError, FileLoadError)):
                raise
            logger.error(f"Failed to load molecular structure from {filepath}: {e}")
            raise FileLoadError(f"Could not parse molecular structure file {filepath}: {e}") from e
    
    def _validate_direct_input(
        self,
        coordinates: Union[List[List[float]], np.ndarray],
        elements: Union[List[str], List[int], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validate and process direct coordinate and element input.
        
        Args:
            coordinates: Atomic coordinates
            elements: Element symbols or atomic numbers
            
        Returns:
            Tuple of (coordinates, elements) as numpy arrays
            
        Raises:
            InvalidMoleculeError: If input data is invalid
        """
        logger.debug("Validating direct input coordinates and elements")
        
        # Validate length consistency
        if len(coordinates) != len(elements):
            raise InvalidMoleculeError(
                f"Coordinates (len: {len(coordinates)}) and elements "
                f"(len: {len(elements)}) must have the same length"
            )
        
        if len(coordinates) == 0:
            raise InvalidMoleculeError("Cannot create molecule with zero atoms")
        
        # Process coordinates
        coordinates = self._process_coordinates(coordinates)
        
        # Process elements
        elements = self._process_elements(elements)
        
        logger.debug(f"Validated {len(elements)} atoms")
        return coordinates, elements
    
    def _process_coordinates(
        self, 
        coordinates: Union[List[List[float]], np.ndarray]
    ) -> np.ndarray:
        """
        Process and validate coordinate data.
        
        Args:
            coordinates: Raw coordinate data
            
        Returns:
            Processed coordinates as numpy array with shape (n_atoms, 3)
            
        Raises:
            InvalidMoleculeError: If coordinates are invalid
        """
        # Convert to numpy array
        if not isinstance(coordinates, np.ndarray):
            try:
                coordinates = np.array(coordinates)
            except (ValueError, TypeError) as e:
                raise InvalidMoleculeError(
                    "Coordinates must be a numpy array or list of lists with shape (n_atoms, 3)"
                ) from e
        
        # Validate shape
        if coordinates.ndim != 2:
            raise InvalidMoleculeError(
                f"Coordinates must be 2D array, got {coordinates.ndim}D"
            )
        
        if coordinates.shape[1] != 3:
            raise InvalidMoleculeError(
                f"Coordinates must have 3 dimensions (x,y,z), got {coordinates.shape[1]}"
            )
        
        # Ensure float dtype
        if not np.issubdtype(coordinates.dtype, np.floating):
            try:
                coordinates = coordinates.astype(float)
            except (ValueError, TypeError) as e:
                raise InvalidMoleculeError("Coordinates must be numeric") from e
        
        # Check for invalid values
        if not np.all(np.isfinite(coordinates)):
            raise InvalidMoleculeError("Coordinates contain NaN or infinite values")
        
        return coordinates
    
    def _process_elements(
        self,
        elements: Union[List[str], List[int], np.ndarray]
    ) -> np.ndarray:
        """
        Process and validate element data.
        
        Args:
            elements: Raw element data (symbols or atomic numbers)
            
        Returns:
            Processed element symbols as numpy array
            
        Raises:
            InvalidMoleculeError: If elements are invalid
        """
        # Convert to numpy array
        if not isinstance(elements, np.ndarray):
            try:
                elements = np.array(elements)
            except (ValueError, TypeError) as e:
                raise InvalidMoleculeError(
                    "Elements must be a numpy array or list"
                ) from e
        
        # Get allowed elements from config
        try:
            allowed_elements = list(config.get("atomic_numbers").get("values").keys())
        except (KeyError, TypeError) as e:
            raise InvalidMoleculeError("Could not load allowed elements from config") from e
        
        # Handle atomic numbers (convert to symbols)
        if len(elements) > 0 and all(isinstance(element, numbers.Integral) for element in elements):
            logger.debug("Converting atomic numbers to element symbols")
            try:
                elements = np.array([allowed_elements[element - 1] for element in elements])
            except (IndexError, TypeError) as e:
                raise InvalidMoleculeError(
                    f"Invalid atomic number found. Must be between 1 and {len(allowed_elements)}"
                ) from e
        
        # Validate element symbols
        invalid_elements = [elem for elem in elements if elem not in allowed_elements]
        if invalid_elements:
            raise InvalidMoleculeError(
                f"Invalid elements found: {invalid_elements}. "
                f"Allowed elements: {allowed_elements[:10]}..."  # Show first 10
            )
        
        return elements

    def _from_file(self, filepath: str) -> Tuple[int, np.ndarray, List[str]]:
        """
        Legacy method for backward compatibility.
        
        Args:
            filepath: Path to molecular structure file
            
        Returns:
            Tuple of (n_atoms, coordinates, elements)
        """
        logger.warning("Using deprecated _from_file method. Use _load_from_file instead.")
        coordinates, elements = self._load_from_file(filepath)
        return len(elements), coordinates, elements.tolist()

    def _get_atom_data(self) -> None:
        """
        Load atomic properties from config for all atoms in the molecule.
        
        This method populates atomic properties like masses, covalent radii,
        electronegativity, etc. from the configuration data.
        
        Raises:
            InvalidMoleculeError: If atomic data cannot be loaded
        """
        logger.debug("Loading atomic properties from config")
        
        try:
            # Get atomic data for all elements
            list_of_dicts = [self._get_data_for_element(element) for element in self.elements]
            
            # Combine into arrays
            result = defaultdict(list)
            for d in list_of_dicts:
                for key, value in d.items():
                    result[key].append(value)
            
            # Set attributes on the molecule
            for key, value in result.items():
                try:
                    setattr(self, key, np.array(value))
                except ValueError:
                    # For non-uniform data, keep as list
                    setattr(self, key, value)
            
            # Process metal atoms
            self.metal_atoms = np.where(self.is_metal == 1)[0]
            self.is_metal_matrix = np.zeros((self.n_atoms, self.n_atoms), dtype=int)
            self.is_metal_matrix[self.metal_atoms, :] = 1
            self.is_metal_matrix[:, self.metal_atoms] = 1
            
            logger.debug(f"Loaded atomic properties for {self.n_atoms} atoms")
            
        except Exception as e:
            logger.error(f"Failed to load atomic properties: {e}")
            raise InvalidMoleculeError(f"Could not load atomic properties: {e}") from e

    def _get_data_for_element(self, element: str) -> Dict[str, Union[int, float]]:
        """
        Get atomic properties for a specific element from config.

        Args:
            element: Element symbol (e.g., 'C', 'H', 'O')

        Returns:
            Dictionary with atomic properties for the element

        Raises:
            InvalidMoleculeError: If element data cannot be found
        """
        try:
            atomic_number = config.config_data["atomic_numbers"]["values"].get(element)
            is_metal = int(config.config_data["metal_classification"]["values"][atomic_number - 1] > 0)
            mass = config.config_data["masses"]["values"][atomic_number - 1]

            if atomic_number is None:
                raise InvalidMoleculeError(f"Unknown element: {element}")
            
            return {
                "atomic_numbers": atomic_number,
                "masses": mass,
                "is_metal": is_metal,
            }
            
        except (KeyError, IndexError, TypeError) as e:
            raise InvalidMoleculeError(f"Could not get data for element {element}: {e}") from e
    
    def get_formula(self) -> str:
        """
        Get the molecular formula as a string.
        
        Returns:
            Molecular formula (e.g., 'C6H6' for benzene)
        """
        from collections import Counter
        element_counts = Counter(self.elements)
        
        # Sort by element symbol for consistent output
        formula_parts = []
        for element in sorted(element_counts.keys()):
            count = element_counts[element]
            if count == 1:
                formula_parts.append(element)
            else:
                formula_parts.append(f"{element}{count}")
        
        return "".join(formula_parts)
    
    def get_center_of_mass(self) -> np.ndarray:
        """
        Calculate the center of mass of the molecule.
        
        Returns:
            Center of mass coordinates as numpy array [x, y, z]
        """
        total_mass = np.sum(self.masses)
        center_of_mass = np.sum(self.coordinates * self.masses[:, np.newaxis], axis=0) / total_mass
        return center_of_mass
    
    def get_total_mass(self) -> float:
        """
        Get the total molecular mass.
        
        Returns:
            Total mass in atomic mass units
        """
        return float(np.sum(self.masses))
    
    def __repr__(self) -> str:
        """String representation of the molecule."""
        return f"Molecule(n_atoms={self.n_atoms}, formula='{self.get_formula()}', charge={self.total_charge})"
    
    def __str__(self) -> str:
        """Human-readable string representation."""
        return f"Molecule with {self.n_atoms} atoms ({self.get_formula()})"

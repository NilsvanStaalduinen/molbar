"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""
import os
import logging
import numbers
import sys
import time
from typing import Union, Tuple, List

import numpy as np

from molbar.barcodes.molbar import get_molbar
from molbar.data.config import config
from molbar.utils.debug import _get_debug_path, _print_debug_data, _mkdir_debug_path
from molbar.utils.input import _get_molbar_bond_hindrance, _transform_molbar_bond_hindrance

# Module logger
logger = logging.getLogger(__name__)

# Development mode flag - can be configured externally
molbar_dev = True

# Cache for element data to avoid repeated creation
_ELEMENT_DATA_CACHE = None


def _load_element_data() -> List[str]:
    """
    Load periodic table element data from config with caching for performance.
    
    Returns:
        List[str]: List of element symbols from H to Og, loaded from config system.
        
    Example:
        >>> elements = _load_element_data()
        >>> print(elements[:5])  # ['H', 'He', 'Li', 'Be', 'B']
    """
    global _ELEMENT_DATA_CACHE
    
    if _ELEMENT_DATA_CACHE is not None:
        return _ELEMENT_DATA_CACHE
    
    logger.debug("Loading periodic table element data from config")
    
    try:
        _ELEMENT_DATA_CACHE = config.get_element_symbols()
        logger.debug(f"Loaded {len(_ELEMENT_DATA_CACHE)} element symbols from config")
        return _ELEMENT_DATA_CACHE
    except Exception as e:
        logger.error(f"Failed to load element data from config: {e}")
        # Fallback to hardcoded data for backward compatibility
        logger.warning("Using fallback hardcoded element data")
        _ELEMENT_DATA_CACHE = [
            "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
            "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
            "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
            "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
            "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
            "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
            "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
            "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
            "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
            "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
            "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
            "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
        ]
        return _ELEMENT_DATA_CACHE


def _process_single_constraint(
    single_constraint: Union[str, dict, None] = None, 
    file: str = None
) -> dict:
    """
    Process a single constraint for the molecular barcode calculation.
    
    Handles various constraint input formats including string paths to constraint
    files, dictionaries with constraint definitions, or None for no constraints.
    
    Args:
        single_constraint: A constraint specification. Can be:
            - str: Path to a constraint file
            - dict: Direct constraint dictionary 
            - None: No constraints (returns empty dict)
        file: Filepath to the input molecular structure file. Used for
            constraint file resolution and validation.
    
    Returns:
        dict: Processed constraint dictionary ready for molecular calculations.
            Empty dict if no constraints specified.
    
    Raises:
        ValueError: If constraint format is invalid or unsupported.
        
    Example:
        >>> # No constraints
        >>> constraints = _process_single_constraint()
        >>> print(constraints)  # {}
        
        >>> # Dictionary constraints  
        >>> constraints = _process_single_constraint({'dihedrals': [[1,2,3,4]]})
        >>> print(constraints)  # {'dihedrals': [[1,2,3,4]]}
    """
    logger.debug(f"Processing constraint: {type(single_constraint)} for file: {file}")
    
    if not single_constraint or (isinstance(single_constraint, str) and not single_constraint.strip()):
        logger.debug("No constraints specified, returning empty dict")
        return {}
        
    if isinstance(single_constraint, str):
        logger.debug(f"Loading constraints from file: {single_constraint}")
        try:
            constraints = _get_molbar_bond_hindrance(single_constraint)
            processed_constraints = _transform_molbar_bond_hindrance(constraints)
            logger.debug("Successfully processed constraints from file")
            return processed_constraints
        except Exception as e:
            logger.error(f"Failed to process constraint file {single_constraint}: {e}")
            raise ValueError(f"Failed to process constraint file {single_constraint}: {e}")
            
    elif isinstance(single_constraint, dict):
        logger.debug("Using dictionary constraints directly")
        return single_constraint
        
    else:
        error_msg = f"Invalid constraint type: {type(single_constraint)}. Must be str, dict, or None."
        logger.error(error_msg)
        raise ValueError(error_msg)


def _validate_coordinates(coordinates: Union[np.ndarray, List]) -> None:
    """
    Validate molecular coordinates for barcode calculation.
    
    Ensures coordinates are properly formatted as a 3D array (N atoms × 3 dimensions).
    Supports both numpy arrays and Python lists.
    
    Args:
        coordinates: Molecular coordinates as either:
            - np.ndarray of shape (N, 3) where N is number of atoms
            - list of lists where each inner list has 3 float coordinates
    
    Raises:
        ValueError: If coordinates format is invalid or not 3-dimensional.
        
    Example:
        >>> coords = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]  # Valid
        >>> _validate_coordinates(coords)  # No exception
        
        >>> bad_coords = [[0.0, 0.0], [1.0, 1.0]]  # Missing z coordinates
        >>> _validate_coordinates(bad_coords)  # Raises ValueError
    """
    logger.debug(f"Validating coordinates of type: {type(coordinates)}")
    
    if coordinates is None:
        raise ValueError("Coordinates cannot be None")
    
    if isinstance(coordinates, np.ndarray):
        if coordinates.ndim != 2:
            raise ValueError(f"Coordinates array must be 2D, got {coordinates.ndim}D")
        if coordinates.shape[1] != 3:
            raise ValueError(f"Coordinates must have 3 dimensions (x,y,z), got {coordinates.shape[1]}")
        if coordinates.shape[0] == 0:
            raise ValueError("Coordinates array cannot be empty")
        logger.debug(f"Valid numpy array coordinates: {coordinates.shape[0]} atoms")
            
    elif isinstance(coordinates, list):
        if len(coordinates) == 0:
            raise ValueError("Coordinates list cannot be empty")
        
        for i, coord in enumerate(coordinates):
            if not isinstance(coord, ( List, Tuple, np.ndarray)):
                raise ValueError(f"Coordinate {i} must be a list, Tuple, or array, got {type(coord)}")
            if len(coord) != 3:
                raise ValueError(f"Coordinate {i} must have exactly 3 dimensions, got {len(coord)}")
            
            # Check if coordinates are numeric
            try:
                [float(x) for x in coord]
            except (ValueError, TypeError) as e:
                raise ValueError(f"Coordinate {i} contains non-numeric values: {coord}") from e
                
        logger.debug(f"Valid list coordinates: {len(coordinates)} atoms")
        
    else:
        raise ValueError(f"Invalid coordinate type: {type(coordinates)}. Must be numpy array or list")


def _validate_elements(
    elements: Union[ List, np.ndarray],
    coordinates: Union[ List, np.ndarray],
    allowed_elements: List[str],
) -> None:
    """
    Validate element symbols/numbers for molecular barcode calculation.
    
    Ensures element list matches coordinate count and contains valid element
    symbols or atomic numbers from the periodic table.
    
    Args:
        elements: List of element symbols (e.g., ['C', 'H', 'H']) or atomic 
            numbers (e.g., [6, 1, 1]) representing atoms in the molecule.
        coordinates: Corresponding molecular coordinates for length validation.
        allowed_elements: List of valid element symbols from periodic table.
    
    Raises:
        ValueError: If element count doesn't match coordinates or contains
            invalid element symbols/numbers.
            
    Example:
        >>> elements = ['C', 'H', 'H', 'H', 'H']  # Methane
        >>> coords = [[0,0,0], [1,1,1], [-1,-1,1], [1,-1,-1], [-1,1,-1]]
        >>> allowed = ['H', 'C', 'N', 'O']  # Subset for example
        >>> _validate_elements(elements, coords, allowed)  # No exception
    """
    logger.debug("Validating elements against coordinates")
    
    if elements is None:
        raise ValueError("Elements cannot be None")
    
    logger.debug(f"Validating {len(elements)} elements against {len(coordinates)} coordinates")
    
    if len(elements) == 0:
        raise ValueError("Elements list cannot be empty")
    
    if len(elements) != len(coordinates):
        raise ValueError(
            f"Number of elements ({len(elements)}) must match number of "
            f"coordinates ({len(coordinates)})"
        )
    
    # Validate each element
    invalid_elements = []
    for i, element in enumerate(elements):
        is_valid = False
        
        # Check if it's a valid element symbol
        if isinstance(element, str) and element in allowed_elements:
            is_valid = True
        # Check if it's a valid atomic number (integer 1-118)
        elif isinstance(element, numbers.Integral) and 1 <= element <= 118:
            is_valid = True
        
        if not is_valid:
            invalid_elements.append((i, element))
    
    if invalid_elements:
        error_details = [f"position {i}: '{elem}'" for i, elem in invalid_elements[:5]]
        if len(invalid_elements) > 5:
            error_details.append(f"... and {len(invalid_elements) - 5} more")
        
        raise ValueError(
            f"Invalid elements found at {error_details}. "
            f"Elements must be valid symbols (e.g., 'C', 'H', 'O') or "
            f"atomic numbers (1-118)."
        )
    
    logger.debug("All elements validated successfully")


def _process_input(
    file: str = None,
    coordinates: Union[np.ndarray, List] = None,
    elements: Union[ List, np.ndarray] = None,
    single_constraint: Union[str, dict, None] = None
) -> Tuple[dict, bool]:
    """
    Process and validate input parameters for molecular barcode calculation.
    
    Handles two input modes: file-based (from molecular structure files) or
    coordinate-based (direct coordinates and elements). Performs comprehensive
    validation and constraint processing.
    
    Args:
        file: Path to molecular structure file (.xyz, .sdf, .mol, etc).
            Mutually exclusive with coordinates/elements.
        coordinates: Direct molecular coordinates as list or numpy array.
            Must be accompanied by elements parameter.
        elements: Element symbols or atomic numbers corresponding to coordinates.
            Required when using coordinates parameter.
        single_constraint: Optional constraints for the calculation.
    
    Returns:
        Tuple: (processed_constraints, from_file_flag) where:
            - processed_constraints: dict with constraint specifications
            - from_file_flag: bool indicating if input is from file (True) or coordinates (False)
    
    Raises:
        ValueError: If input parameters are invalid, missing, or conflicting.
        
    Example:
        >>> # File-based input
        >>> constraints, from_file = _process_input(file="molecule.xyz")
        >>> print(from_file)  # True
        
        >>> # Coordinate-based input  
        >>> coords = [[0,0,0], [1,1,1]]
        >>> elems = ['C', 'H']
        >>> constraints, from_file = _process_input(coordinates=coords, elements=elems)
        >>> print(from_file)  # False
    """
    logger.debug("Processing input parameters for molecular calculation")
    
    # Process constraints first
    input_constraint = _process_single_constraint(single_constraint, file)

    # Validate input mode selection
    if file is not None and coordinates is not None:
        raise ValueError(
            "Conflicting input modes: both file and coordinates provided. "
            "Please use either file OR coordinates+elements, not both."
        )
    
    if file is None and coordinates is None:
        raise ValueError(
            "No input provided. Please specify either a molecular structure "
            "file OR coordinates with elements."
        )
    
    # Handle file-based input
    if file is not None:
        logger.debug(f"Using file-based input: {file}")
        
        if not isinstance(file, str):
            raise ValueError(f"File path must be a string, got {type(file)}")
        
        if not file.strip():
            raise ValueError("File path cannot be empty")
            
        from_file = True
        
    # Handle coordinate-based input  
    else:  # coordinates is not None
        logger.debug("Using coordinate-based input")
        
        if elements is None:
            raise ValueError(
                "Elements must be provided when using coordinates. "
                "Please specify element symbols (e.g., ['C', 'H', 'H']) or "
                "atomic numbers corresponding to your coordinates."
            )
        
        # Validate coordinates and elements
        allowed_elements = _load_element_data()
        _validate_coordinates(coordinates)
        _validate_elements(elements, coordinates, allowed_elements)
        
        from_file = False
    
    logger.debug(f"Input processing completed, from_file={from_file}")
    return input_constraint, from_file


def _run_molbar_calculation(
    file: str = None,
    coordinates: Union[np.ndarray, List] = None,
    elements: Union[ List, np.ndarray] = None,
    total_charge: int = 0,
    multiplicity: int = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.43,
    single_constraint: Union[str, dict, None] = None,
    debug: bool = False,
    mode: str = "mb",
    timing: bool = False,
    write_trj: bool = False,
    _multiple: bool = False
) -> Union[str, Tuple[str, dict]]:
    """
    Execute molecular barcode calculation with comprehensive error handling.
    
    This is the main calculation runner that processes input parameters, executes
    the core MolBar calculation, handles errors gracefully, and optionally provides
    timing information and debug data.
    
    Args:
        file: Path to molecular structure file. Mutually exclusive with coordinates.
        coordinates: Direct molecular coordinates as list/array.
        elements: Element symbols or atomic numbers for each atom.
        total_charge: Total molecular charge (default: 0).
        multiplicity: Spin multiplicity (default: 1).
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered (default: 0.75).
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered (default: 0.43).
        single_constraint: Optional calculation constraints.
        debug: Whether to return debug data along with barcode.
        mode: Calculation mode ("mb" for MolBar, "topo" for TopoBar).
        timing: Whether to print calculation duration to stderr.
        write_trj: Whether to write trajectory files during calculation.
        _multiple: Internal flag for batch processing mode (default: False).
    
    Returns:
        If debug=False: str (molecular barcode)
        If debug=True: Tuple[str, dict] (barcode, debug_data)
        
    Raises:
        ValueError: If input parameters are invalid.
        MolBarGenerationError: If barcode calculation fails (in production mode).
        
    Example:
        >>> # Simple calculation
        >>> barcode = _run_molbar_calculation(file="molecule.xyz")
        >>> print(f"Barcode: {barcode}")
        
        >>> # With debug information
        >>> barcode, debug_data = _run_molbar_calculation(
        ...     file="molecule.xyz", debug=True
        ... )
        
        >>> # With custom multiplicity and thresholds
        >>> barcode = _run_molbar_calculation(
        ...     file="molecule.xyz", 
        ...     multiplicity=3,
        ...     steric_thrs=0.5,
        ...     electronic_thrs=0.3
        ... )
    """
    logger.debug("Starting molecular barcode calculation")
    logger.debug(f"Parameters: file={file}, mode={mode}, debug={debug}, timing={timing}")
    if isinstance(file, str) and debug:
        debug_path = _get_debug_path(file)
        if not os.path.isdir(debug_path):
            _mkdir_debug_path(debug_path)

    # Process and validate inputs
    input_constraint, from_file = _process_input(
        file, coordinates, elements, single_constraint
    )

    # Log calculation start
    input_source = file if from_file else f"{len(coordinates)} coordinates"
    logger.debug(f"Calculating barcode for: {input_source}")
    
    # Start timing
    start_time = time.time()

    # Production mode: catch and handle errors gracefully
    try:
        barcode, debug_data = get_molbar(
            file,
            coordinates,
            elements,
            total_charge,
            multiplicity,
            steric_thrs,
            electronic_thrs,
            single_constraint=input_constraint,
            debug=debug,
            mode=mode,
            write_trj=write_trj
        )
        logger.debug("Barcode calculation completed successfully")
        
    except Exception as e:
        logger.error(f"MolBar calculation failed for {input_source}{str(e)}")
        if not _multiple:
            raise Exception(f"MolBar calculation failed for {input_source}{str(e)}") from e
        # Return error barcode in production mode
        barcode = "Error in MolBar generation. Check STDERR for more information."

            
    logger.debug("Barcode calculation completed successfully")
    
    # Calculate and log timing
    end_time = time.time()
    duration = end_time - start_time
    logger.debug(f"Calculation took {duration:.3f} seconds")
    
    if timing:
        print(f"Duration [s]: {np.round(duration, 3)}", file=sys.stderr)
    
    # Handle debug output to file
    if file is not None and debug and debug_data is not None:
        try:
            _print_debug_data(debug_data, debug_path)
            logger.debug(f"Debug data written to: {debug_path}")
        except Exception as e:
            logger.warning(f"Failed to write debug data: {e}")
    
    # Return results
    if debug:
        return barcode, debug_data
    else:
        return barcode
        
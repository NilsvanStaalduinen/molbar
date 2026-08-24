"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import sys
import copy
import numbers
import os
import numpy as np
from tqdm import tqdm
from typing import Union, List, Tuple, Dict
from joblib import Parallel, delayed
from molbar.barcodes.run_calc import _run_molbar_calculation
from molbar.utils.logger import configure_logging_from_args, log_arguments


class BarcodeError(Exception):
    """Base exception for molecular barcode calculation errors."""
    pass


class InvalidInputError(BarcodeError):
    """Exception raised for invalid input parameters."""
    pass


class CalculationError(BarcodeError):
    """Exception raised when barcode calculation fails."""
    pass


def _configure_library_logging( debug: bool = False, 
                              log_file: str = None, no_console: bool = False) -> None:
    """
    Configure logging for library usage independent of main.py.
    
    This function sets up logging configuration when molbar functions are called
    directly as a library, ensuring proper logging setup without requiring main.py.
    
    Args:
        debug: Enable debug logging  
        log_file: Path to log file
        no_console: Disable console logging
        
    Returns:
        Configured logger instance
    """
    arguments = {
        "debug": debug,
        "log_file": log_file,
        "no_console": no_console
    }
    configure_logging_from_args(arguments)
    
    # Import logger after configuration
    from molbar.utils.logger import logger
    
    # Log configuration if debug enabled
    if debug:
        log_arguments(arguments)
    
    return logger


def _validate_coordinate_inputs(
    list_of_coordinates: List[List[List[float]]],
    list_of_elements: List[List[Union[str, int]]],
    total_charges: Union[int, List[int]],
    input_constraints: List,
    threads: int,
    mode: str,
    multiplicities: Union[int, List[int]] = 1
) -> None:
    """
    Validate input parameters for coordinate-based barcode calculations.

    Args:
        list_of_coordinates: List of molecular coordinate arrays
        list_of_elements: List of element arrays for each molecule
        total_charges: Charge(s) for the molecule(s)
        input_constraints: List of constraint dictionaries
        threads: Number of processing threads
        mode: Calculation mode
        multiplicities: Multiplicity(ies) for the molecule(s)
        
    Raises:
        InvalidInputError: If any input parameter is invalid
    """
    if isinstance(list_of_coordinates, list):
        try:
            if not all([isinstance(coords, list) or isinstance(coords, np.ndarray) for coords in list_of_coordinates]):
                raise Exception
        except Exception:
            raise InvalidInputError("No list of coordinates provided.")
    elif isinstance(list_of_coordinates, np.ndarray):
        try:
            if len(list_of_coordinates.shape) != 3:
                raise Exception
        except Exception:
            raise InvalidInputError("Ensemble coordinates must be three-dimensional (n_struc, n_atoms, 3)")


    if isinstance(list_of_elements, list):
        try:
            if not all([isinstance(elements, list) or isinstance(elements, np.ndarray) for elements in list_of_elements]):
                raise Exception
        except Exception:
            raise InvalidInputError("No list of elements provided.")
    elif isinstance(list_of_elements, np.ndarray):
        try:
            if len(list_of_elements.shape) != 2:
                raise Exception
        except Exception:
            raise InvalidInputError("Ensemble elements must be two-dimensional (n_struc, n_atoms)")
    
    if len(list_of_elements) != len(list_of_coordinates):
        raise InvalidInputError(
            f"Number of element arrays ({len(list_of_elements)}) "
            f"must match number of coordinate arrays ({len(list_of_coordinates)})"
        )
    
    if input_constraints and len(input_constraints) != len(list_of_elements):
        raise InvalidInputError(
            f"Number of constraints ({len(input_constraints)}) "
            f"must match number of molecules ({len(list_of_elements)})"
        )
    
    if isinstance(total_charges, list) and len(total_charges) != len(list_of_elements):
        raise InvalidInputError(
            f"Number of charges ({len(total_charges)}) "
            f"must match number of molecules ({len(list_of_elements)})"
        )

    # Unchecked, a short list would be silently truncated by the zip that feeds
    # the workers, returning fewer barcodes than molecules without any error.
    if isinstance(multiplicities, list) and len(multiplicities) != len(list_of_elements):
        raise InvalidInputError(
            f"Number of multiplicities ({len(multiplicities)}) "
            f"must match number of molecules ({len(list_of_elements)})"
        )

    if threads < 1:
        raise InvalidInputError(f"Number of threads must be at least 1, got {threads}")
    
    valid_modes = {"mb", "topo"}
    if mode not in valid_modes:
        raise InvalidInputError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")


def _validate_file_inputs(
    files: List[str],
    total_charges: Union[int, List[int]],
    input_constraints: List,
    threads: int,
    mode: str,
    multiplicities: Union[int, List[int]] = 1
) -> None:
    """
    Validate input parameters for file-based barcode calculations.

    Args:
        files: List of file paths
        total_charges: Charge(s) for the molecule(s)
        input_constraints: List of constraint files
        threads: Number of processing threads
        mode: Calculation mode
        multiplicities: Multiplicity(ies) for the molecule(s)
        
    Raises:
        InvalidInputError: If any input parameter is invalid
    """
    if not files:
        raise InvalidInputError("No files provided")
    
    if input_constraints and len(input_constraints) != len(files):
        raise InvalidInputError(
            f"Number of constraint files ({len(input_constraints)}) "
            f"must match number of input files ({len(files)})"
        )
    
    if isinstance(total_charges, list) and len(total_charges) != len(files):
        raise InvalidInputError(
            f"Number of charges ({len(total_charges)}) "
            f"must match number of files ({len(files)})"
        )

    # See _validate_coordinate_inputs: a short list is otherwise dropped silently.
    if isinstance(multiplicities, list) and len(multiplicities) != len(files):
        raise InvalidInputError(
            f"Number of multiplicities ({len(multiplicities)}) "
            f"must match number of files ({len(files)})"
        )

    if threads < 1:
        raise InvalidInputError(f"Number of threads must be at least 1, got {threads}")
    
    valid_modes = {"mb", "topo"}
    if mode not in valid_modes:
        raise InvalidInputError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")


def get_molbars_from_coordinates(
    list_of_coordinates: List[List[List[float]]],
    list_of_elements: List[List[Union[str, int]]],
    total_charges: Union[int, List[int]] = 0,
    multiplicities: Union[int, List[int]] = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.66,
    return_data: bool = False,
    threads: int = 1,
    timing: bool = False,
    input_constraints: List = None,
    progress: bool = False,
    mode: str = "mb",
    debug: bool = False,
    log_file: str = None,
    no_console: bool = False
) -> Union[List[str], List[Union[str, dict]]]:
    """
    Calculate molecular barcodes for multiple molecules from their atomic coordinates.
    
    This function processes multiple molecular structures in parallel, computing their
    molecular barcodes based on 3D atomic coordinates and element information.
    
    Args:
        list_of_coordinates: A list of molecular geometries, where each geometry is
            provided by atomic Cartesian coordinates with shape (n_atoms, 3).
        list_of_elements: A list of element lists for each molecule. Either element
            symbols (e.g., 'C', 'H', 'O') or atomic numbers can be used.
        total_charges: Total molecular charge(s). Can be a single integer applied to
            all molecules or a list of charges for each molecule. Default is 0.
        multiplicities: Spin multiplicity(ies). Can be a single integer applied to
            all molecules or a list of multiplicities for each molecule. Default is 1.
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered. Default is 0.75.
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered. Default is 0.66.
        return_data: If True, returns both barcode and calculation data.
            If False, returns only the barcode string. Default is False.
        threads: Number of threads to use for parallel processing. Recommended for
            processing multiple molecules simultaneously. Default is 1.
        timing: If True, prints the duration of each calculation. Default is False.
        input_constraints: List of constraint dictionaries for each molecule.
            Used only in exceptional cases. Default is None.
        progress: If True, displays a progress bar during calculation. Default is False.
        mode: Calculation mode. Options are:
            - "mb": Full molecular barcode calculation (default)
            - "topo": Topology-only calculation
        debug: If True, returns additional debug information along with the barcode.
            Default is False.
        log_file: Path to a custom log file. If None, uses default logging configuration.
        no_console: If True, disables console logging and only logs to the file.
    
    Returns:
        List of molecular barcodes (strings) if return_data=False, or
        List of Tuples containing (barcode, calculation_data) if return_data=True.
    
    Raises:
        InvalidInputError: If input parameters are invalid or inconsistent.
        CalculationError: If the barcode calculation fails.
        
    Example:
        >>> coords = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]  # H2 molecule
        >>> elements = [['H', 'H']]
        >>> barcodes = get_molbars_from_coordinates(coords, elements)
        >>> print(barcodes[0])  # Print H2 barcode
    """
    # Configure logging for library usage
    logger = _configure_library_logging(debug, log_file, no_console)
    
    # Log function entry
    logger.debug("Starting molecular barcode calculation from coordinates")
    logger.debug(f"Processing {len(list_of_elements)} molecules with coordinates")
    
    try:
        # Validate input parameters
        _validate_coordinate_inputs(
            list_of_coordinates, list_of_elements, total_charges,
            input_constraints, threads, mode, multiplicities
        )
        
        # Prepare input parameters
        if not input_constraints:
            input_constraints = [None] * len(list_of_elements)
            
        if isinstance(total_charges, numbers.Integral):
            total_charges = [total_charges] * len(list_of_elements)
        if isinstance(multiplicities, numbers.Integral):
            multiplicities = [multiplicities] * len(list_of_elements)
        
        logger.debug(f"Processing configuration: threads={threads}, mode={mode}, progress={progress}")
        
        # Run calculations with or without progress bar
        if progress:
            results = Parallel(n_jobs=threads)(
                delayed(_run_molbar_calculation)(
                    coordinates=coord,
                    elements=elem,
                    total_charge=total_charge,
                    multiplicity=multiplicity,
                    steric_thrs=steric_thrs,
                    electronic_thrs=electronic_thrs,
                    single_constraint=copy.deepcopy(single_constraint),
                    debug=return_data,
                    timing=timing,
                    mode=mode,
                    write_trj=False,  # No trajectory writing for coordinate input
                    _multiple=True
                )
                for single_constraint, coord, elem, total_charge, multiplicity in tqdm(
                    zip(
                        input_constraints,
                        list_of_coordinates,
                        list_of_elements,
                        total_charges,
                        multiplicities
                    ),
                    total=len(list_of_elements),
                    file=sys.stderr,
                    desc="Calculating barcodes"
                )
            )
        else:
            results = Parallel(n_jobs=threads)(
                delayed(_run_molbar_calculation)(
                    coordinates=coord,
                    elements=elem,
                    total_charge=total_charge,
                    multiplicity=multiplicity,
                    steric_thrs=steric_thrs,
                    electronic_thrs=electronic_thrs,
                    single_constraint=copy.deepcopy(single_constraint),
                    debug=return_data,
                    timing=timing,
                    mode=mode,
                    write_trj=False,
                    _multiple=True
                )
                for single_constraint, coord, elem, total_charge, multiplicity in zip(
                    input_constraints,
                    list_of_coordinates,
                    list_of_elements,
                    total_charges,
                    multiplicities
                )
            )
        
        logger.debug(f"Successfully calculated {len(results)} molecular barcodes")
        return results
        
    except Exception as e:
        logger.error(f"Failed to calculate molecular barcodes: {e}")
        raise CalculationError(f"Barcode calculation failed: {e}") from e


def get_molbar_from_coordinates(
    coordinates: List[List[float]],
    elements: List[Union[str, int]],
    total_charge: int = 0,
    multiplicity: int = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.66,   
    return_data: bool = False,
    timing: bool = False,
    input_constraint: Dict= None,
    mode: str = "mb",
    debug: bool = False,
    log_file: str = None,
    no_console: bool = False

) -> Union[str, Tuple]:
    """
    Calculate a molecular barcode for a single molecule from its atomic coordinates.
    
    This function computes the molecular barcode for a single molecular structure
    based on 3D atomic coordinates and element information.
    
    Args:
        coordinates: Molecular geometry provided by atomic Cartesian coordinates
            with shape (n_atoms, 3). Each row represents [x, y, z] coordinates
            for one atom.
        elements: List of elements in the molecule. Either element symbols
            (e.g., 'C', 'H', 'O') or atomic numbers can be used.
        total_charge: Total molecular charge. Default is 0.
        multiplicity: Spin multiplicity. Default is 1.
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered. Default is 0.75.
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered. Default is 0.66.
        return_data: If True, returns both barcode and calculation data.
            If False, returns only the barcode string. Default is False.
        timing: If True, prints the duration of the calculation. Default is False.
        input_constraint: Dictionary of additional constraints for the calculation.
            Used only in exceptional cases. Default is None.
        mode: Calculation mode. Options are:
            - "mb": Full molecular barcode calculation (default)
            - "topo": Topology-only calculation
        debug: If True, returns additional debug information along with the barcode.
            Default is False.
        log_file: Path to a custom log file. If None, uses default logging configuration.
        no_console: If True, disables console logging and only logs to the file.
    
    Returns:
        Molecular barcode as a string if return_data=False, or
        Tuple of (barcode, calculation_data) if return_data=True.
    
    Raises:
        InvalidInputError: If input parameters are invalid.
        CalculationError: If the barcode calculation fails.
        
    Example:
        >>> coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]  # H2 molecule
        >>> elements = ['H', 'H']
        >>> barcode = get_molbar_from_coordinates(coords, elements)
        >>> print(f"H2 barcode: {barcode}")
    """
    # Configure logging for library usage
    logger = _configure_library_logging(debug, log_file, no_console)
    
    # Log function entry
    logger.debug("Starting single molecule barcode calculation from coordinates")
    
    try:
        # Validate inputs
        if not isinstance(coordinates, list) and not isinstance(coordinates, np.ndarray):
            raise InvalidInputError("No coordinates provided")
        if not isinstance(elements, list) and not isinstance(elements, np.ndarray):
            raise InvalidInputError("No elements provided")
        
        coordinates = np.array(coordinates)
        if len(coordinates.shape) != 2 or coordinates.shape[1] != 3:
            raise InvalidInputError("Coordinates must be a two-dimensional array with shape (n_atoms, 3)")
        if len(coordinates) != len(elements):
            raise InvalidInputError(
                f"Number of coordinates ({len(coordinates)}) "
                f"must match number of elements ({len(elements)})"
            )
        valid_modes = {"mb", "topo"}
        if mode not in valid_modes:
            raise InvalidInputError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")
        
        logger.debug(f"Processing molecule with {len(elements)} atoms, mode: {mode}")
        
        result = _run_molbar_calculation(
            coordinates=coordinates,
            elements=elements,
            total_charge=total_charge,
            multiplicity=multiplicity,
            steric_thrs=steric_thrs,
            electronic_thrs=electronic_thrs,
            single_constraint=input_constraint,
            debug=return_data,
            timing=timing,
            mode=mode,
            write_trj=False  # No trajectory writing for coordinate input
        )
        
        logger.debug("Successfully calculated molecular barcode")
        return result
        
    except Exception as e:
        logger.error(f"Failed to calculate molecular barcode: {e}")
        raise CalculationError(f"Barcode calculation failed: {e}") from e


def get_molbars_from_files(
    files: List[str],
    total_charges: Union[int, List[int]] = 0,
    multiplicities: Union[int, List[int]] = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.66,
    return_data: bool = False,
    threads: int = 1,
    timing: bool = False,
    input_constraints: List[str] = None,
    progress: bool = False,
    mode: str = "mb",
    write_trj: bool = False,
    debug: bool = False,
    log_file: str = None,
    no_console: bool = False
) -> Union[List[str], List[Tuple]]:
    """
    Calculate molecular barcodes for multiple molecules from structure files.
    
    This function processes multiple molecular structure files in parallel,
    computing their molecular barcodes. Supports various file formats including
    .xyz, .sdf, and .mol files.
    
    Args:
        files: List of file paths containing molecular structure information.
            Supported formats: .xyz, .sdf, .mol
        total_charges: Total molecular charge(s). Can be a single integer applied
            to all molecules or a list of charges for each file. Default is 0.
        multiplicities: Spin multiplicity(ies). Can be a single integer applied to
            all molecules or a list of multiplicities for each file. Default is 1.
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered. Default is 0.75.
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered. Default is 0.66.
        return_data: If True, returns both barcode and calculation data.
            If False, returns only barcode strings. Default is False.
        threads: Number of threads to use for parallel processing. Recommended
            when processing multiple files. Default is 1.
        timing: If True, prints the duration of each calculation. Default is False.
        input_constraints: List of constraint file paths (.yml format) corresponding
            to each input file. Used only in exceptional cases. Default is None.
        progress: If True, displays a progress bar during calculation. Default is False.
        mode: Calculation mode. Options are:
            - "mb": Full molecular barcode calculation (default)
            - "topo": Topology-only calculation
        write_trj: If True, writes trajectory files during the unification process.
            Default is False.
        debug: If True, returns additional debug information along with the barcode.
            Default is False.
        log_file: Path to a custom log file. If None, uses default logging configuration.
        no_console: If True, disables console logging and only logs to the file.
    
    Returns:
        List of molecular barcodes (strings) if return_data=False, or
        List of Tuples containing (barcode, calculation_data) if return_data=True.
    
    Raises:
        InvalidInputError: If input parameters are invalid or inconsistent.
        CalculationError: If any barcode calculation fails.
        FileNotFoundError: If any input file is not found.
        
    Example:
        >>> files = ['molecule1.xyz', 'molecule2.xyz', 'molecule3.xyz']
        >>> barcodes = get_molbars_from_files(files, threads=4, progress=True)
        >>> print(f"Calculated {len(barcodes)} barcodes")
    """
    # Configure logging for library usage
    logger = _configure_library_logging(debug, log_file, no_console)
    
    # Log function entry
    logger.debug("Starting molecular barcode calculation from files")
    logger.debug(f"Processing {len(files)} molecular structure files")
    
    try:
        # Validate input parameters
        _validate_file_inputs(files, total_charges, input_constraints, threads, mode,
                              multiplicities)
        
        # Check if all files exist
        for file_path in files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Input file not found: {file_path}")
        
        # Prepare input parameters
        if not input_constraints:
            input_constraints = [None] * len(files)
            
        if isinstance(total_charges, numbers.Integral):
            total_charges = [total_charges] * len(files)
        if isinstance(multiplicities, numbers.Integral):
            multiplicities = [multiplicities] * len(files)

        logger.debug(f"Processing with {threads} threads, mode: {mode}, write_trj: {write_trj}")

        # Run calculations with or without progress bar
        if progress:
            results = Parallel(n_jobs=threads)(
                delayed(_run_molbar_calculation)(
                    file=file,
                    total_charge=charge,
                    multiplicity=multiplicity,
                    steric_thrs=steric_thrs,
                    electronic_thrs=electronic_thrs,
                    single_constraint=copy.deepcopy(single_constraint),
                    debug=return_data,
                    timing=timing,
                    mode=mode,
                    write_trj=write_trj,
                    _multiple=True
                )
                for single_constraint, charge, multiplicity, file in tqdm(
                    zip(input_constraints, total_charges, multiplicities, files),
                    total=len(files),
                    file=sys.stderr,
                    desc="Processing files"
                )
            )
        else:
            results = Parallel(n_jobs=threads)(
                delayed(_run_molbar_calculation)(
                    file=file,
                    total_charge=charge,
                    multiplicity=multiplicity,
                    steric_thrs=steric_thrs,
                    electronic_thrs=electronic_thrs,
                    single_constraint=copy.deepcopy(single_constraint),
                    debug=return_data,
                    timing=timing,
                    mode=mode,
                    write_trj=write_trj,
                    _multiple=True
                )
                for single_constraint, charge, multiplicity, file in zip(
                    input_constraints, total_charges, multiplicities, files
                )
            )
        
        logger.debug(f"Successfully calculated {len(results)} molecular barcodes from files")
        return results
        
    except Exception as e:
        raise CalculationError(e) from e


def get_molbar_from_file(
    file: str,
    total_charge: int = 0,
    multiplicity: int = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.66,
    return_data: bool = False,
    timing: bool = False,
    input_constraint: Dict= None,
    mode: str = "mb",
    write_trj: bool = False,
    debug: bool = False,
    log_file: str = None,
    no_console: bool = False
) -> Union[str, Tuple]:
    """
    Calculate a molecular barcode for a single molecule from a structure file.
    
    This function computes the molecular barcode for a single molecular structure
    loaded from a file. Supports various file formats including .xyz, .sdf, and .mol.
    
    Args:
        file: Path to the file containing molecular structure information.
            Supported formats: .xyz, .sdf, .mol
        total_charge: Total molecular charge. Default is 0.
        multiplicity: Spin multiplicity. Default is 1.
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered. Default is 0.75.
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered. Default is 0.66.
        return_data: If True, returns both barcode and calculation data.
            If False, returns only the barcode string. Default is False.
        timing: If True, prints the duration of the calculation. Default is False.
        input_constraint: Dictionary of additional constraints for the calculation.
            Used only in exceptional cases. Default is None.
        mode: Calculation mode. Options are:
            - "mb": Full molecular barcode calculation (default)
            - "topo": Topology-only calculation
        write_trj: If True, writes trajectory files during the unification process.
            Default is False.
        debug: If True, returns additional debug information along with the barcode.
            Default is False.
        log_file: Path to a custom log file. If None, uses default logging configuration.
        no_console: If True, disables console logging and only logs to the file.
    
    Returns:
        Molecular barcode as a string if return_data=False, or
        Tuple of (barcode, calculation_data) if return_data=True.
    
    Raises:
        InvalidInputError: If input parameters are invalid.
        FileNotFoundError: If the input file is not found.
        CalculationError: If the barcode calculation fails.
        
    Example:
        >>> barcode = get_molbar_from_file('caffeine.xyz')
        >>> print(f"Caffeine barcode: {barcode}")
        
        >>> barcode, data = get_molbar_from_file('complex.xyz', 
        ...                                     return_data=True, 
        ...                                     mode='mb')
        >>> print(f"Complex barcode: {barcode}")
        >>> print(f"Calculation took {data.get('timing', 'N/A')} seconds")
    """
    logger = _configure_library_logging(debug, log_file, no_console)
    
    # Log function entry
    logger.debug("Starting single molecule barcode calculation from file")
    logger.debug(f"Processing molecular structure file: {file}")
    
    try:
        # Validate inputs
        if not file:
            raise InvalidInputError("No file path provided")
        
        if not os.path.exists(file):
            raise FileNotFoundError(f"Input file not found: {file}")
        
        if not os.path.isfile(file):
            raise InvalidInputError(f"Path is not a file: {file}")
        
        valid_modes = {"mb", "topo"}
        if mode not in valid_modes:
            raise InvalidInputError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")
        
        logger.debug(f"Processing file: {file}, mode: {mode}, write_trj: {write_trj}")

        result = _run_molbar_calculation(
            file=file,
            total_charge=total_charge,
            multiplicity=multiplicity,
            steric_thrs=steric_thrs,
            electronic_thrs=electronic_thrs,
            single_constraint=input_constraint,
            debug=return_data,
            timing=timing,
            mode=mode,
            write_trj=write_trj
        )
        
        logger.debug(f"Successfully calculated barcode for file: {file}")
        return result
        
    except Exception as e:
        raise CalculationError(f"{e}") from e

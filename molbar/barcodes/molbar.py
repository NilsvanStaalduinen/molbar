"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import time
from decimal import Decimal, ROUND_HALF_UP
from collections import Counter
from importlib.metadata import version
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from molbar.utils.debug import _get_debug_path, _prepare_debug_data, _mkdir_debug_path
from molbar.molecule.molecule import Molecule
from molbar.topology.topology import _define_bonds, _define_bonds_from_constraints, _get_topology_barcode
from molbar.topology.priorities import _calculate_priorities
from molbar.geometry.geometry import _classify_geometries
from molbar.topology.rings import _find_rings
from molbar.topography.steric_hinderance import _analyze_hindered_single_bonds
from molbar.constraints.bond_constraints import _define_bond_constraints
from molbar.constraints.geometry_constraints import _define_geometry_constraints
from molbar.constraints.ring_constraints import _define_ring_constraints
from molbar.constraints.double_bond_constraints import _define_double_bond_constraints
from molbar.constraints.allene_constraints import _define_allene_bond_constraints
from molbar.topography.topography import _idealize_fragments, _get_topography_barcode
from molbar.chirality.chirality import _determine_absolute_configuration, _get_chirality_barcode
from molbar.utils.logger import logger


class MolBarError(Exception):
    """Base exception for MolBar-related errors."""
    pass


class MoleculeInitializationError(MolBarError):
    """Raised when molecule initialization fails."""
    pass


class ConstraintValidationError(MolBarError):
    """Raised when constraint validation fails."""
    pass


class BarcodeGenerationError(MolBarError):
    """Raised when barcode generation fails."""
    pass


class SpectrumProcessingError(MolBarError):
    """Raised when spectrum processing fails."""
    pass


def get_molbar(
    file: Optional[str] = None,
    coordinates: Optional[List[List[float]]] = None,
    elements: Optional[List[str]] = None,
    total_charge: int = 0,
    multiplicity: int = 1,
    steric_thrs: float = 0.75,
    electronic_thrs: float = 0.66,
    mode: str = "mb",
    single_constraint: Optional[Dict[str, Any]] = None,
    debug: bool = False,
    write_trj: bool = False
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Generate a molecular barcode (MolBar) or topology barcode (TopoBar).
    
    This function is the main entry point for generating molecular barcodes. It processes
    molecular data through a comprehensive pipeline including topology analysis, geometry
    classification, chirality determination, and constraint handling.
    
    Args:
        file: Path to molecular file (xyz, mol, etc.). Can be None if coordinates provided.
        coordinates: List of atomic coordinates [[x1,y1,z1], [x2,y2,z2], ...]. 
                    Can be None if file provided.
        elements: List of element symbols ['C', 'H', 'O', ...]. Required if coordinates provided.
        total_charge: Total molecular charge. Defaults to 0.
        multiplicity: Spin multiplicity. Defaults to 1.
        steric_thrs: Steric hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as sterically hindered. Defaults to 0.75.
        electronic_thrs: Electronic hindrance threshold (probability) for bond classification.
            Lower values classify more bonds as electronically hindered. Defaults to 0.66.
        mode: Barcode mode - "mb" for full MolBar, "topo" for topology-only TopoBar.
        single_constraint: Dictionary containing constraint specifications for dihedral angles.
        debug: Enable debug mode for detailed calculation data and intermediate results.
        write_trj: Whether to write trajectory files during calculation.
        
    Returns:
        Tuple containing:
        - Generated barcode string (MolBar or TopoBar format)
        - Debug data dictionary if debug=True, None otherwise
        
    Raises:
        MoleculeInitializationError: If molecule initialization fails
        ConstraintValidationError: If constraint validation fails
        BarcodeGenerationError: If barcode generation fails
        ValueError: If invalid input parameters provided
        
    Examples:
        >>> # Generate MolBar from file
        >>> molbar, debug_data = get_molbar(file="molecule.xyz", debug=True)
        
        >>> # Generate TopoBar from coordinates
        >>> coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        >>> elements = ['C', 'H']
        >>> topobar, _ = get_molbar(coordinates=coords, elements=elements, mode="topo")
        
        >>> # Generate MolBar with constraints
        >>> constraints = {"dihedrals": [{"atoms": [0,1,2,3], "dihedral": 180.0}]}
        >>> molbar, _ = get_molbar(file="mol.xyz", single_constraint=constraints)
    """
    logger.debug(f"Starting molecular barcode generation in mode: {mode}")
    # Validate input parameters
    _validate_molbar_inputs(file, coordinates, elements, mode, total_charge, multiplicity, steric_thrs, electronic_thrs)

    try:
        # Initialize molecule object
        logger.debug("Initializing molecule object")
        mol = Molecule(file, coordinates, elements, total_charge, multiplicity, steric_thrs, electronic_thrs)
        mol.timings = {}
        # Apply constraints if provided
        if single_constraint:
            mol.constraints = single_constraint
        
        # Configure molecule properties
        mol.debug = debug
        mol.write_trj = write_trj
        if mol.write_trj:
            mol.debug_path = _get_debug_path(file)
            _mkdir_debug_path(mol.debug_path)
        
        # Execute molecular analysis pipeline
        logger.debug("Starting molecular analysis pipeline")
        if mol.constraints and "custom_wbo" in mol.constraints.keys():
            logger.debug("Using custom WBO values from constraints")
            _define_bonds_from_constraints(mol)
        else:
            start = time.time()
            _define_bonds(mol)
            mol.timings['topology'] = time.time() - start
        
        start = time.time()
        _get_topology_barcode(mol)
        end = time.time()
        mol.timings['Topology Barcode'] = end - start
        
        # Handle topology-only mode
        if mode == "topo":
            logger.debug("Generating topology barcode (TopoBar)")
            topobar = _get_topobar(mol)
            debug_data = _prepare_debug_data(topobar, mol) if debug else None
            logger.debug("TopoBar generation completed successfully")
            return topobar, debug_data
        
        # Continue with full molecular barcode pipeline
        logger.debug("Executing full molecular analysis pipeline")

        _execute_molecular_analysis_pipeline(mol)
            
        # Generate final barcode
        logger.debug("Generating molecular barcode (MolBar)")
        molbar = _get_molbar(mol)
        debug_data = _prepare_debug_data(molbar, mol) if debug else None
        
        logger.debug("MolBar generation completed successfully")
        return molbar, debug_data
        
    except Exception as e:
        error_msg = f"Failed to generate molecular barcode: {str(e)}"
        if isinstance(e, (MolBarError, ValueError, TypeError)):
            raise
        else:
            raise BarcodeGenerationError(error_msg) from e


def _validate_molbar_inputs(
    file: Optional[str],
    coordinates: Optional[List[List[float]]],
    elements: Optional[List[str]],
    mode: str,
    total_charge: int,
    multiplicity: int,
    steric_thrs: float,
    electronic_thrs: float
) -> None:
    """
    Validate input parameters for get_molbar function.
    
    Args:
        file: Path to molecular file
        coordinates: List of atomic coordinates
        elements: List of element symbols
        mode: Barcode generation mode ("mb" or "topo")
        total_charge: Total molecular charge
        multiplicity: Spin multiplicity (must be >= 1)
        steric_thrs: Steric hindrance threshold (must be between 0.0 and 1.0)
        electronic_thrs: Electronic hindrance threshold (must be between 0.0 and 1.0)
        
    Raises:
        ValueError: If input validation fails
    """
    # Validate that either file or coordinates+elements are provided
    if not file and not (isinstance(coordinates, ( List, np.ndarray)) and isinstance(elements, ( List, np.ndarray))):
        raise ValueError("Either 'file' or both 'coordinates' and 'elements' must be provided")
    
    # Validate coordinates and elements consistency
    if (isinstance(coordinates, ( List, np.ndarray)) and isinstance(elements, ( List, np.ndarray))):
        if len(coordinates) != len(elements):
            raise ValueError(
                f"Coordinates and elements length mismatch: "
                f"{len(coordinates)} coordinates vs {len(elements)} elements"
            )
        
        # Validate coordinate format
        for i, coord in enumerate(coordinates):
            if not isinstance(coord, ( List, Tuple, np.ndarray)) or len(coord) != 3:
                raise ValueError(f"Invalid coordinate at index {i}: expected 3D coordinate")
            
            try:
                [float(x) for x in coord]
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid coordinate values at index {i}: {coord}") from e
    
    # Validate mode
    valid_modes = {"mb", "topo"}
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Valid modes: {valid_modes}")
    
    # Validate total_charge
    try:
        int(total_charge)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid total_charge: {total_charge}") from e

    # Validate multiplicity
    try:
        int(multiplicity)
        assert multiplicity >= 1
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid multiplicity: {multiplicity}") from e
    
    # Validate steric_thrs
    try:
        float(steric_thrs)
        assert 0.0 <= steric_thrs <= 1.0
    except (ValueError, TypeError, AssertionError) as e:
        raise ValueError(f"Invalid steric_thrs: {steric_thrs}. Must be between 0.0 and 1.0") from e
    
    # Validate electronic_thrs
    try:
        float(electronic_thrs)
        assert 0.0 <= electronic_thrs <= 1.0
    except (ValueError, TypeError, AssertionError) as e:
        raise ValueError(f"Invalid electronic_thrs: {electronic_thrs}. Must be between 0.0 and 1.0") from e

def _sort_element_counts(element_counts: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """
    Sort element counts with hydrogen placed at the end.
    
    This function sorts element counts alphabetically but ensures hydrogen (H)
    appears at the end of the list, following standard molecular formula conventions.
    
    Args:
        element_counts: List of Tuples containing (element_symbol, count) pairs
        
    Returns:
        Sorted list with hydrogen moved to the end
        
    Examples:
        >>> counts = [('H', 4), ('C', 2), ('O', 1)]
        >>> _sort_element_counts(counts)
        [('C', 2), ('O', 1), ('H', 4)]
    """
    if not element_counts:
        return []
    
    # Sort alphabetically by element symbol
    element_counts_sorted = sorted(element_counts, key=lambda x: x[0])
    
    # Find and move hydrogen to the end
    hydrogen_index = None
    for i, (element, count) in enumerate(element_counts_sorted):
        if element == "H":
            hydrogen_index = i
            break
    
    if hydrogen_index is not None:
        hydrogen_entry = element_counts_sorted.pop(hydrogen_index)
        element_counts_sorted.append(hydrogen_entry)
        logger.debug("Moved hydrogen to end of molecular formula")
    
    return element_counts_sorted


def _get_molecular_formula(elements: List[str]) -> str:
    """
    Generate molecular formula from a list of elements.
    
    Creates a molecular formula string from element symbols, following standard
    conventions with elements sorted alphabetically and hydrogen at the end.
    
    Args:
        elements: List of element symbols (e.g., ['C', 'H', 'H', 'O'])
        
    Returns:
        Molecular formula string (e.g., 'CHO2' or 'C2H6O')
        
    Raises:
        ValueError: If elements list is empty or contains invalid elements
        
    Examples:
        >>> _get_molecular_formula(['C', 'H', 'H', 'H', 'H'])
        'CH4'
        >>> _get_molecular_formula(['C', 'C', 'H', 'H', 'H', 'H', 'H', 'H', 'O'])
        'C2H6O'
    """
    if len(elements) == 0:
        raise ValueError("Elements list cannot be empty")
    
    if not all(isinstance(elem, str) and elem.strip() for elem in elements):
        raise ValueError("All elements must be non-empty strings")
    
    # Count occurrences of each element
    element_counts = list(Counter(elements).items())
    
    # Sort with hydrogen at the end
    sorted_elements = _sort_element_counts(element_counts)
    
    # Build formula string
    formula = "".join(
        f"{element}{count}" if count > 1 else element
        for element, count in sorted_elements
    )
    
    logger.debug(f"Generated molecular formula: {formula}")
    return formula

def _get_rounded_spectrum_as_str(spectrum: List[float]) -> str:
    """
    Convert spectrum values to rounded string representation.
    
    This function processes spectrum values by rounding them to appropriate precision
    and formatting them as a space-separated string. It handles edge cases like
    negative zero values.
    
    Args:
        spectrum: List of spectrum values (eigenvalues, frequencies, etc.)
        
    Returns:
        Space-separated string of rounded spectrum values
        
    Raises:
        SpectrumProcessingError: If spectrum processing fails
        ValueError: If spectrum contains invalid values
        
    Examples:
        >>> _get_rounded_spectrum_as_str([1.234, 2.567, -0.001])
        '1 3 0'
        >>> _get_rounded_spectrum_as_str([10.6, 20.4, 30.8])
        '11 20 31'
    """
    if len(spectrum) == 0:
        return ""
    
    # Validate spectrum values
    if not all(isinstance(val, (int, float, np.number)) for val in spectrum):
        raise ValueError("Spectrum must contain only numeric values")
    
    try:
        # Convert to Decimal with 3 decimal precision
        decimal_spectrum = [
            Decimal(str(float(eps))).quantize(Decimal("1.000"), rounding=ROUND_HALF_UP)
            for eps in spectrum
        ]
        
        # Round to integers
        rounded_spectrum = [
            eps.quantize(Decimal("1"), rounding=ROUND_HALF_UP) 
            for eps in decimal_spectrum
        ]
        
        # Convert to string and handle negative zero
        spectrum_str = " ".join([str(eps) for eps in rounded_spectrum])
        
        # Clean up negative zero artifacts
        if "-0" in spectrum_str:
            spectrum_str = spectrum_str.replace("-0", "0")
        
        logger.debug(f"Processed spectrum: {len(spectrum)} values -> '{spectrum_str}'")
        return spectrum_str
        
    except (ValueError, TypeError, ArithmeticError) as e:
        error_msg = f"Failed to process spectrum: {str(e)}"
        logger.error(error_msg)
        raise SpectrumProcessingError(error_msg) from e

def _get_molbar(mol: Any) -> str:
    """
    Generate a complete molecular barcode (MolBar) string.
    
    This function creates the final MolBar string containing all molecular
    descriptors including topology, topography, and chirality information.
    The version field is appended with 'M' if non-standard thresholds are used.
    
    Args:
        mol: Molecule object containing all calculated spectra and properties.
            Must have: elements, total_charge, multiplicity, steric_thrs, electronic_thrs,
            topology_spectrum, heavy_topology_spectrum, topography_spectrum, chirality_spectrum.
        
    Returns:
        Complete MolBar string with all molecular descriptors in the format:
        MolBar | version | formula | charge | multiplicity | topo | heavy_topo | topography | chirality
        
    Raises:
        BarcodeGenerationError: If barcode generation fails
        
    Examples:
        >>> molbar = _get_molbar(mol)
        >>> print(molbar)
        'MolBar | 1.0.0 | CH4 | 0 | 1 | 1 2 3 | 4 5 6 | 7 8 9 | 10 11 12'
    """
    try:
        logger.debug("Generating complete molecular barcode (MolBar)")
        
        # Get package version
        mb_version = version("molbar")
        
        # Generate molecular formula
        molecular_formula = _get_molecular_formula(mol.elements)
        
        # Get total charge as integer
        total_charge = int(mol.total_charge)

        # Get multiplicity as integer
        multiplicity = int(mol.multiplicity)

        input_file = mol.constraints and len(mol.constraints.keys()) > 0
        custom_steric = mol.steric_thrs != 0.75
        custom_electronic = mol.electronic_thrs != 0.66

        if input_file or custom_steric or custom_electronic:
            mb_version += "M"
            logger.debug("Non-standard thresholds or constraints detected, appending 'M' to version")

        # Process all spectrum components
        topology_spectrum_str = _get_rounded_spectrum_as_str(mol.topology_spectrum)
        heavy_topology_spectrum_str = _get_rounded_spectrum_as_str(mol.heavy_topology_spectrum)
        topography_spectrum_str = _get_rounded_spectrum_as_str(mol.topography_spectrum)
        chirality_spectrum_str = _get_rounded_spectrum_as_str(mol.chirality_spectrum)
        
        # Construct final barcode string
        molbar = (
            f"MolBar | {mb_version} | {molecular_formula} | {total_charge} | {multiplicity} | "
            f"{topology_spectrum_str} | {heavy_topology_spectrum_str} | "
            f"{topography_spectrum_str} | {chirality_spectrum_str} "
        )
        
        logger.debug(f"Generated MolBar: {molecular_formula} (charge: {total_charge})")
        return molbar
        
    except Exception as e:
        error_msg = f"Failed to generate MolBar: {str(e)}"
        logger.error(error_msg)
        raise BarcodeGenerationError(error_msg) from e


def _get_topobar(mol: Any) -> str:
    """
    Generate a topology-only barcode (TopoBar) string.
    
    This function creates a TopoBar string containing only topological
    information without geometry, chirality, or constraint data.
    
    Args:
        mol: Molecule object containing topology spectra
        
    Returns:
        TopoBar string with topology descriptors only
        
    Raises:
        BarcodeGenerationError: If barcode generation fails
        
    Examples:
        >>> topobar = _get_topobar(mol)
        >>> print(topobar)
        'TopoBar | 1.0.0 | CH4 | 0 | 1 2 3 | 4 5 6'
    """
    try:
        logger.debug("Generating topology barcode (TopoBar)")
        
        # Get package version
        mb_version = version("molbar")
        
        # Generate molecular formula
        molecular_formula = _get_molecular_formula(mol.elements)
        
        # Get total charge as integer
        total_charge = int(mol.total_charge)

        # Get multiplicity as integer
        multiplicity = int(mol.multiplicity)
        
        # Process topology spectra only
        topology_spectrum_str = _get_rounded_spectrum_as_str(mol.topology_spectrum)
        heavy_topology_spectrum_str = _get_rounded_spectrum_as_str(mol.heavy_topology_spectrum)

        input_file = mol.constraints and len(mol.constraints.keys()) > 0
        custom_steric = mol.steric_thrs != 0.75
        custom_electronic = mol.electronic_thrs != 0.66

        if input_file or custom_steric or custom_electronic:
            mb_version += "M"
            logger.debug("Non-standard thresholds or constraints detected, appending 'M' to version")
        
        # Construct TopoBar string
        topobar = (
            f"TopoBar | {mb_version} | {molecular_formula} | {total_charge} | {multiplicity} | "
            f"{topology_spectrum_str} | {heavy_topology_spectrum_str}"
        )
        
        logger.debug(f"Generated TopoBar: {molecular_formula} (charge: {total_charge})")
        return topobar
        
    except Exception as e:
        error_msg = f"Failed to generate TopoBar: {str(e)}"
        logger.error(error_msg)
        raise BarcodeGenerationError(error_msg) from e
    

def _execute_molecular_analysis_pipeline(mol: Any) -> None:
    """
    Execute the complete molecular analysis pipeline with robust error handling.
    
    This function runs all molecular analysis steps in the correct order with
    comprehensive error handling, progress tracking, and validation.
    
    Args:
        mol: Molecule object to analyze
        
    Raises:
        BarcodeGenerationError: If any pipeline step fails
    """
    # Define pipeline steps with descriptions and dependencies
    pipeline_steps = [
        {
            'function': _calculate_priorities,
            'name': 'Priority Calculation',
            'description': 'Calculating atomic priorities for stereochemistry',
            'requires': ['topology_spectrum']
        },
        {
            'function': _find_rings,
            'name': 'Ring Detection',
            'description': 'Identifying ring structures',
            'requires': ['cn_matrix']
        },
        {
            'function': lambda m: _classify_geometries(m, m.cn_matrix),
            'name': 'Geometry Classification', 
            'description': 'Classifying molecular geometries',
            'requires': ['cn_matrix']
        },
        {
            'function': _define_bond_constraints,
            'name': 'Bond Constraints',
            'description': 'Defining bond length constraints',
            'requires': ['cn_matrix']
        },
        {
            'function': _define_geometry_constraints,
            'name': 'Geometry Constraints',
            'description': 'Defining geometric constraints',
            'requires': ['geometry_classes']
        },
        {
            'function': _define_ring_constraints,
            'name': 'Ring Constraints',
            'description': 'Defining ring-specific constraints',
            'requires': ['rings']
        },
        {
            'function': _define_double_bond_constraints,
            'name': 'Double Bond Constraints',
            'description': 'Defining double bond constraints',
            'requires': ['analyzed_rigid_bonds']
        },
        {
            'function': _define_allene_bond_constraints,
            'name': 'Allene Constraints',
            'description': 'Defining allene-specific constraints',
            'requires': ['analyzed_rigid_bonds']
        },
        {
            'function': _idealize_fragments,
            'name': 'Fragment Idealization',
            'description': 'Idealizing molecular fragments',
            'requires': ['bond_constraints']
        },
        {
            'function': _analyze_hindered_single_bonds,
            'name': 'Steric Hindrance Analysis',
            'description': 'Analyzing sterically hindered bonds',
            'requires': ['unified_coulomb_matrix']
        },
        {
            'function': _determine_absolute_configuration,
            'name': 'Chirality Determination',
            'description': 'Determining absolute configuration',
            'requires': ['priorities', 'geometry_classes']
        },
        {
            'function': _get_topography_barcode,
            'name': 'Topography Barcode',
            'description': 'Generating topography spectrum',
            'requires': ['unified_coulomb_matrix']
        },
        {
            'function': _get_chirality_barcode,
            'name': 'Chirality Barcode',
            'description': 'Generating chirality spectrum',
            'requires': ['analyzed_absolute_configuration']
        }
    ]
    
    total_steps = len(pipeline_steps)
    logger.debug(f"Starting molecular analysis pipeline ({total_steps} steps)")
    
    # Execute pipeline with error handling and progress tracking
    for step_num, step in enumerate(pipeline_steps, 1):
        step_name = step['name']
        step_description = step['description']
        
        try:
            logger.debug(f"Step {step_num}/{total_steps}: {step_description}")
            
            # Validate prerequisites
            _validate_pipeline_prerequisites(mol, step.get('requires', []), step_name)
            
            # Execute step with timing
            
            start_time = time.time()
            
            step['function'](mol)
            
            elapsed_time = time.time() - start_time
            
            mol.timings[step_name] = elapsed_time

            logger.debug(f"Completed {step_name} in {elapsed_time:.3f}s")
            
        except Exception as e:
            error_msg = f" at step {step_num} ({step_name}): {str(e)}"
            raise BarcodeGenerationError(error_msg) from e
    
    logger.debug("Molecular analysis pipeline completed successfully")


def _validate_pipeline_prerequisites(mol: Any, requirements: List[str], step_name: str) -> None:
    """
    Validate that required molecular properties exist before running a pipeline step.
    
    Args:
        mol: Molecule object
        requirements: List of required property names
        step_name: Name of the current step for error reporting
        
    Raises:
        BarcodeGenerationError: If required properties are missing
    """
    for requirement in requirements:
        if not hasattr(mol, requirement):
            raise BarcodeGenerationError(
                f"Step '{step_name}' requires '{requirement}' but it's not available"
            )
        
        attr_value = getattr(mol, requirement)
        if attr_value is None:
            raise BarcodeGenerationError(
                f"Step '{step_name}' requires '{requirement}' but it's None"
            )

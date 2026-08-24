"""
Enhanced input processing module for molecular bond hindrance specification.

This module provides functionality for reading, validating, and transforming
bond hindrance specifications from YAML input files. It supports electronic
and steric bond hindrance specifications with proper validation and error handling.
"""

import yaml
from typing import Dict, List, Any, Union
from pathlib import Path

from molbar.utils.logger import logger

# Type aliases for better readability
BondHindranceDict = Dict[str, Any]
BondSpec = Dict[str, Union[List[int], str]]


def _validate_input_file(input_file: str) -> None:
    """
    Validate that the input file exists and is readable.
    
    Args:
        input_file: Path to the input file to validate.
        
    Raises:
        FileNotFoundError: If the file doesn't exist.
        PermissionError: If the file is not readable.
        ValueError: If the path is invalid.
    """
    if not input_file or not isinstance(input_file, str):
        raise ValueError("Input file path must be a non-empty string")
    
    file_path = Path(input_file)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {input_file}")
    
    if not file_path.stat().st_size > 0:
        logger.warning(f"Input file is empty: {input_file}")


def _validate_bond_hindrance_data(input_data: BondHindranceDict, input_file: str) -> None:
    """
    Validate the structure and content of bond hindrance data.
    
    Args:
        input_data: Parsed bond hindrance data to validate.
        input_file: Path to input file (for error messages).
        
    Raises:
        ValueError: If the data structure is invalid.
        ValueError: If bond hindrance values are invalid.
    """
    # Handle None/empty data (from empty YAML files)
    if input_data is None:
        logger.warning(f"Input file contains empty data: {input_file}")
        return
        
    if not isinstance(input_data, dict):
        raise ValueError(f"Input file must contain a dictionary, got {type(input_data)}: {input_file}")
    
    if not input_data:
        logger.warning(f"Input file contains empty data: {input_file}")
        return

    # Validate allowed keys - only bond_hindrance is allowed
        # Validate allowed keys
    allowed_keys = {"bond_hindrance", "custom_wbo"}
    invalid_keys = set(input_data.keys()) - allowed_keys
    if invalid_keys:
        raise ValueError(f"Invalid keys in input file {input_file}. Only {allowed_keys} are allowed: {invalid_keys}")
    
    # Validate bond hindrance structure if present
    if "bond_hindrance" in input_data:
        bond_hindrance = input_data["bond_hindrance"]
        if not isinstance(bond_hindrance, list):
            raise ValueError(f"'bond_hindrance' must be a list in {input_file}")
        
        # Validate each bond hindrance specification
        _validate_bond_hindrance_constraints(bond_hindrance, input_file)

    # Validate custom WBO structure if present
    if "custom_wbo" in input_data:
        _validate_custom_wbo(input_data["custom_wbo"], input_file)


def _validate_bond_hindrance_constraints(bond_hindrance: List[Dict], input_file: str) -> None:
    """
    Validate bond hindrance constraint specifications.
    
    Args:
        bond_hindrance: List of bond hindrance specifications to validate.
        input_file: Path to the input file for error reporting.
        
    Raises:
        ValueError: If any bond hindrance specification is invalid.
    """
    if not isinstance(bond_hindrance, list):
        raise ValueError(f"'bond_hindrance' must be a list in {input_file}")
    
    valid_types = {"electronic", "steric"}
    
    for i, bond_spec in enumerate(bond_hindrance):
        if not isinstance(bond_spec, dict):
            raise ValueError(f"Bond hindrance {i} must be a dictionary in {input_file}")
        
        # Check required keys
        required_keys = {"atoms", "type"}
        missing_keys = required_keys - set(bond_spec.keys())
        if missing_keys:
            raise ValueError(f"Bond hindrance {i} missing required keys {missing_keys} in {input_file}")
        
        # Validate atoms
        atoms = bond_spec["atoms"]
        if not isinstance(atoms, list) or len(atoms) != 2:
            raise ValueError(f"Bond hindrance {i} atoms must be a list of 2 integers in {input_file}")
        
        for j, atom in enumerate(atoms):
            if not isinstance(atom, int) or atom < 1:
                raise ValueError(f"Bond hindrance {i} atom {j} must be a positive integer in {input_file}")
        
        # Validate type
        hindrance_type = bond_spec["type"]
        if not isinstance(hindrance_type, str) or hindrance_type not in valid_types:
            raise ValueError(f"Bond hindrance {i} type must be one of {valid_types} in {input_file}")

def _validate_custom_wbo(custom_wbo: Dict[str, List], input_file: str) -> None:
    """
    Validate custom WBO (Wiberg Bond Order) specifications.
    
    Args:
        custom_wbo: Dictionary containing 'bonds' and 'wbo' lists.
        input_file: Path to the input file for error reporting.
        
    Raises:
        ValueError: If custom WBO specification is invalid.
    """
    if not isinstance(custom_wbo, dict):
        raise ValueError(f"'custom_wbo' must be a dictionary in {input_file}")
    
    # Check required keys
    required_keys = {"bonds", "wbo"}
    missing_keys = required_keys - set(custom_wbo.keys())
    if missing_keys:
        raise ValueError(f"'custom_wbo' missing required keys {missing_keys} in {input_file}")
    
    bonds = custom_wbo["bonds"]
    wbo_values = custom_wbo["wbo"]
    
    # Validate bonds
    if not isinstance(bonds, list):
        raise ValueError(f"'custom_wbo.bonds' must be a list in {input_file}")
    
    for i, bond in enumerate(bonds):
        if not isinstance(bond, list) or len(bond) != 2:
            raise ValueError(f"Bond {i} in custom_wbo must be a list of 2 integers in {input_file}")
        
        for j, atom in enumerate(bond):
            if not isinstance(atom, int) or atom < 1:
                raise ValueError(f"Bond {i} atom {j} in custom_wbo must be a positive integer in {input_file}")
    
    # Validate WBO values
    if not isinstance(wbo_values, list):
        raise ValueError(f"'custom_wbo.wbo' must be a list in {input_file}")

    if len(bonds) != len(wbo_values):
        raise ValueError(
            f"Number of bonds ({len(bonds)}) must match number of WBO values ({len(wbo_values)}) in {input_file}"
        )
    
    for i, wbo in enumerate(wbo_values):
        if not isinstance(wbo, (int, float)):
            raise ValueError(f"WBO value {i} must be a number in {input_file}")
        
        if wbo < 0:
            raise ValueError(f"WBO value {i} must be non-negative in {input_file}")
        

def _get_molbar_bond_hindrance(input_file: str) -> BondHindranceDict:
    """
    Read and validate bond hindrance specifications from a YAML input file.

    Args:
        input_file: Path to the YAML input file containing bond hindrance specs.

    Returns:
        Dictionary containing the parsed bond hindrance data.

    Raises:
        FileNotFoundError: If the input file doesn't exist.
        ValueError: If the file format or structure is invalid.
        yaml.YAMLError: If the YAML parsing fails.
        ValueError: If bond hindrance values are invalid.
        
    Example:
        >>> hindrance = _get_molbar_bond_hindrance("bond_hindrance.yml")
        >>> print(hindrance["bond_hindrance"])
        [{"atoms": [1, 2], "type": "electronic"}]
    """
    logger.debug(f"Reading bond hindrance from file: {input_file}")
    
    # Validate file existence and readability
    _validate_input_file(input_file)
    
    try:
        with open(input_file, "r", encoding="utf-8") as file:
            input_data = yaml.safe_load(file)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML format in {input_file}: {e}") from e
    except UnicodeDecodeError as e:
        raise ValueError(f"File encoding error in {input_file}: {e}") from e
    
    # Validate bond hindrance data structure and content
    _validate_bond_hindrance_data(input_data, input_file)
    
    logger.debug(f"Successfully loaded bond hindrance from {input_file}")
    return input_data or {}


def _transform_molbar_bond_hindrance(input_data: BondHindranceDict) -> BondHindranceDict:
    """
    Transform bond hindrance specifications to MolBar internal format.

    Adjusts atom indices from 1-based to 0-based numbering for consistency
    with internal molecular structure representation. Also transforms custom WBO data.

    Args:
        input_data: Raw bond hindrance data from input file.

    Returns:
        Dictionary with transformed bond hindrance and custom WBO ready for MolBar processing.
        
    Example:
        >>> input_data = {"bond_hindrance": [{"atoms": [1,2], "type": "electronic"}]}
        >>> result = _transform_molbar_bond_hindrance(input_data)
        >>> print(result["bond_hindrance"][0]["atoms"])  # [0, 1]
        [0, 1]
    """
    logger.debug("Transforming bond hindrance data for MolBar")
    
    if not input_data:
        logger.debug("No bond hindrance data to transform")
        return {}
    
    result = {}
    
    # Transform bond hindrance
    bond_hindrance = input_data.get("bond_hindrance", [])
    if bond_hindrance:
        transformed_hindrance = []
        
        logger.debug(f"Processing {len(bond_hindrance)} bond hindrance specifications")
        
        for i, spec in enumerate(bond_hindrance):
            try:
                # Convert 1-based to 0-based atom indices
                atoms_0_based = [atom - 1 for atom in spec["atoms"]]
                
                transformed_spec = {
                    "atoms": atoms_0_based,
                    "type": spec["type"]
                }
                transformed_hindrance.append(transformed_spec)
                
                logger.debug(f"Transformed bond hindrance {i}: atoms {spec['atoms']} → {atoms_0_based}, "
                           f"type: {spec['type']}")
                
            except (KeyError, TypeError, ValueError) as e:
                logger.error(f"Failed to transform bond hindrance specification {i}: {e}")
                raise ValueError(f"Invalid bond hindrance specification {i}: {e}") from e
        
        result["bond_hindrance"] = transformed_hindrance
        logger.debug(f"Transformation complete: {len(transformed_hindrance)} bond hindrance specifications processed")
    
    # Transform custom WBO
    custom_wbo = input_data.get("custom_wbo")
    if custom_wbo:
        logger.debug(f"Processing {len(custom_wbo['bonds'])} custom WBO specifications")
        
        try:
            # Convert 1-based to 0-based atom indices for bonds
            transformed_bonds = [[atom - 1 for atom in bond] for bond in custom_wbo["bonds"]]
            
            result["custom_wbo"] = {
                "bonds": transformed_bonds,
                "wbo": custom_wbo["wbo"]
            }
            
            logger.debug(f"Transformed {len(transformed_bonds)} custom WBO entries")
            
        except (KeyError, TypeError, ValueError) as e:
            logger.error(f"Failed to transform custom WBO: {e}")
            raise ValueError(f"Invalid custom WBO specification: {e}") from e
    
    return result


def load_and_transform_bond_hindrance(input_file: str) -> BondHindranceDict:
    """
    Convenience function to load and transform bond hindrance specifications in one step.
    
    Args:
        input_file: Path to the YAML bond hindrance file.
        
    Returns:
        Transformed bond hindrance specifications ready for MolBar processing.
        
    Raises:
        ValueError: If the input file doesn't exist.
        ValueError: If the file format is invalid.
        ValueError: If bond hindrance values are invalid.
    """
    logger.debug(f"Loading and transforming bond hindrance from {input_file}")
    
    raw_data = _get_molbar_bond_hindrance(input_file)
    transformed_data = _transform_molbar_bond_hindrance(raw_data)
    
    hindrance_count = len(transformed_data.get("bond_hindrance", []))
    logger.debug(f"Successfully processed {hindrance_count} bond hindrance specifications from {input_file}")
    
    return transformed_data


def validate_bond_hindrance_file(input_file: str) -> bool:
    """
    Validate a bond hindrance file without loading it.
    
    Args:
        input_file: Path to the bond hindrance file to validate.
        
    Returns:
        True if the file is valid, False otherwise.
        
    Example:
        >>> if validate_bond_hindrance_file("bond_hindrance.yml"):
        ...     hindrance = load_and_transform_bond_hindrance("bond_hindrance.yml")
    """
    try:
        _get_molbar_bond_hindrance(input_file)
        return True
    except Exception:
        return False


DEFAULT_WBO_CONNECTIVITY_THRS = 0.6
DEFAULT_WBO_ELECTRONIC_THRS = 1.25


def load_xtb_wbo_file(
    wbo_file: str,
    connectivity_thrs: float = DEFAULT_WBO_CONNECTIVITY_THRS,
    electronic_thrs: float = DEFAULT_WBO_ELECTRONIC_THRS,
) -> BondHindranceDict:
    """
    Read a plain Wiberg bond order file as written by an xtb single point.

    The file holds one bond per line as ``atom_i atom_j wbo`` with 1-based atom
    indices, e.g.::

                   1           2   1.0200031639346172
                   2           3   1.7001228737759995

    Bonds at or above ``connectivity_thrs`` define the connectivity; the
    remaining weak interactions xtb also reports are dropped. Bonds at or above
    ``electronic_thrs`` are additionally treated as electronically hindered.

    This is an alternative to specifying ``custom_wbo`` in a YAML input file and
    produces the same constraint structure, already converted to 0-based indices.

    Args:
        wbo_file: Path to the xtb wbo file.
        connectivity_thrs: Minimum bond order for two atoms to count as bonded.
        electronic_thrs: Minimum bond order for a bond to count as electronically
            hindered (rigid).

    Returns:
        Constraint dictionary with a ``custom_wbo`` entry holding 0-based bonds,
        their bond orders and the electronic threshold to apply.

    Raises:
        ValueError: If the file is missing, empty, or contains a malformed line.
    """
    path = Path(wbo_file)
    if not path.is_file():
        raise ValueError(f"WBO file not found: {wbo_file}")

    if connectivity_thrs > electronic_thrs:
        raise ValueError(
            f"Connectivity threshold ({connectivity_thrs}) must not exceed the "
            f"electronic threshold ({electronic_thrs}); no bond could be hindered."
        )

    bonds: List[List[int]] = []
    orders: List[float] = []
    skipped = 0

    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue

        fields = line.split()
        if len(fields) != 3:
            raise ValueError(
                f"Malformed line {line_number} in {wbo_file}: expected "
                f"'atom_i atom_j wbo', got {raw_line!r}"
            )

        try:
            atom_i, atom_j = int(fields[0]), int(fields[1])
            order = float(fields[2])
        except ValueError as e:
            raise ValueError(f"Malformed line {line_number} in {wbo_file}: {e}") from e

        if atom_i < 1 or atom_j < 1:
            raise ValueError(
                f"Line {line_number} in {wbo_file}: atom indices are 1-based, "
                f"got {atom_i} and {atom_j}"
            )
        if atom_i == atom_j:
            raise ValueError(
                f"Line {line_number} in {wbo_file}: self-bond on atom {atom_i}"
            )

        if order < connectivity_thrs:
            skipped += 1
            continue

        bonds.append([atom_i - 1, atom_j - 1])
        orders.append(order)

    if not bonds:
        raise ValueError(
            f"No bonds at or above the connectivity threshold ({connectivity_thrs}) "
            f"in {wbo_file}"
        )

    logger.debug(
        f"Loaded {len(bonds)} bonds from {wbo_file} "
        f"(connectivity_thrs={connectivity_thrs}, electronic_thrs={electronic_thrs}, "
        f"{skipped} below threshold)"
    )

    return {
        "custom_wbo": {
            "bonds": bonds,
            "wbo": orders,
            "electronic_thrs": electronic_thrs,
        }
    }
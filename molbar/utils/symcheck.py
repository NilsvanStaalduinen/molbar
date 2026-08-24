"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import re
import warnings
import numpy as np
from molbar.utils.logger import logger
from pymatgen.core import Molecule, Element
from pymatgen.symmetry.analyzer import PointGroupAnalyzer


def _map_priorities_to_symbols(priorities):
    """
    Map unique priority values to valid element symbols (H, He, Li, ...),
    so symmetry uses 'priority classes' instead of real atomic numbers.
    """
    priorities_arr = np.asarray(priorities, dtype=float)
    try:
        uniq = sorted(set(priorities_arr.tolist()))
        if len(uniq) > 118:
            raise ValueError(
                f"Too many unique priorities ({len(uniq)}). Max supported is 118."
            )
    except ValueError as e:
        # Everything above 118 is mapped to 118 (Oganesson).
        logger.warning(f"{e} Mapping all priorities above 118 to 118.")
        priorities_arr = np.minimum(priorities_arr, 118.0)
        uniq = sorted(set(priorities_arr.tolist()))

    p_to_symbol = {
        p: Element.from_Z(i + 1).symbol  # 1->H, 2->He, ...
        for i, p in enumerate(uniq)
    }
    return [p_to_symbol[p] for p in priorities_arr.tolist()]


def _is_chiral_schoenflies(symbol: str) -> bool:
    """
    Determines if a point group is chiral based on its Schönflies symbol.
    
    Chiral point groups:
    - Cn: Cyclic groups (proper rotations only)
    - Dn: Dihedral groups (proper rotations only)
    - T, O, I: The purely rotational polyhedral groups
    
    Achiral point groups (excluded by this logic):
    - Cnv, Cnh, Dnh, Dnd (contain mirror planes)
    - Sn, Ci, Cs (contain improper rotations, inversion, or planes)
    - Td, Th, Oh, Ih (contain mirror planes or inversion)
    """
    # Remove whitespace and ensure consistent casing if necessary
    pg = symbol.strip()

    # 1. The purely rotational polyhedral groups
    if pg in {"T", "O", "I"}:
        return True

    # 2. The Cn and Dn groups
    # The regex [CD]\d+ matches 'C' or 'D' followed only by digits.
    # This correctly ignores groups with 'v', 'h', 'd', or 's' suffixes.
    if re.fullmatch(r"[CD]\d+", pg):
        return True

    return False

def determine_potential_chirality(coordinates, priorities, tolerance=0.3, eigen_tolerance=1e-3, matrix_tolerance=0.1):
    """
    Determine if a molecule can be chiral based on its geometry and priorities.

    Args:
        coordinates: array of atomic coordinates
        priorities: list of per-atom priority values (same length as atom count)
        tolerance: pymatgen point-group distance tolerance
    """
    if len(priorities) != len(coordinates):
        raise ValueError(
            f"Priorities length ({len(priorities)}) != number of atoms ({len(coordinates)})."
        )
    priority_symbols = _map_priorities_to_symbols(priorities)
    mol = Molecule(priority_symbols, coordinates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=np.exceptions.ComplexWarning)
        pga = PointGroupAnalyzer(mol, tolerance=tolerance, eigen_tolerance=eigen_tolerance, matrix_tolerance=matrix_tolerance)
    sch = pga.sch_symbol 
    return _is_chiral_schoenflies(sch), sch


"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from scipy.stats import rankdata
from molbar.molecule.molecule import Molecule


def _get_densities(mol: Molecule, thrs: int = 8, occupation_threshold: float = 1e-3) -> np.ndarray:
    """
    Calculates the electron densities for the molecule based on its topology orbitals and spectrum.
    
    The function first constructs the occupation vector, `occ_vec`, by assigning occupation numbers (2 for occupied 
    orbitals, 0 for unoccupied ones) to molecular orbitals based on the values in the topology spectrum. Then, the 
    density matrix `P` is calculated by multiplying the topology orbitals matrix by the occupation vector. The diagonal 
    of the resulting density matrix is extracted as the electron densities. Finally, the densities are rounded.
    
    Args:
        mol (Molecule): The molecule object, which contains the topology spectrum and topology orbitals.
        thrs (int, optional): The precision (number of decimal places) to round the calculated densities. Defaults to 8.
        occupation_threshold (float, optional): Threshold for determining occupied orbitals. Defaults to 1e-3.
    
    Returns:
        numpy.ndarray: A vector containing the rounded electron densities for each atom.
        
    Raises:
        AttributeError: If required topology attributes are missing from the molecule.
        ValueError: If matrix dimensions are incompatible or inputs are invalid.
    """
    # Validate required attributes
    if not hasattr(mol, 'topology_spectrum') or mol.topology_spectrum is None:
        raise AttributeError("Molecule must have 'topology_spectrum' attribute")
    if not hasattr(mol, 'topology_orbitals') or mol.topology_orbitals is None:
        raise AttributeError("Molecule must have 'topology_orbitals' attribute")
    
    # Convert to numpy arrays and validate
    spectrum = np.asarray(mol.topology_spectrum)
    orbitals = np.asarray(mol.topology_orbitals)
    
    if spectrum.ndim != 1:
        raise ValueError("topology_spectrum must be a 1D array")
    if orbitals.ndim != 2:
        raise ValueError("topology_orbitals must be a 2D array")
    if orbitals.shape[1] != len(spectrum):
        raise ValueError("Incompatible dimensions: orbitals columns must match spectrum length")
    
    # Validate inputs
    if thrs < 0:
        raise ValueError("Rounding precision (thrs) must be non-negative")
    if occupation_threshold < 0:
        raise ValueError("Occupation threshold must be non-negative")
    
    # Calculate occupation vector (2 for occupied, 0 for unoccupied)
    occ_vec = np.where(spectrum > occupation_threshold, 2.0, 0.0)
    
    # Optimized density matrix calculation: avoid creating full diagonal matrix
    # P = orbitals @ diag(occ_vec) @ orbitals.T = (orbitals * occ_vec) @ orbitals.T
    weighted_orbitals = orbitals * occ_vec[np.newaxis, :]
    P = weighted_orbitals @ orbitals.T
    
    # Extract diagonal (electron densities)
    densities = np.diag(P)
    
    # Round to specified precision
    rounded_densities = np.round(densities, thrs)
    
    return rounded_densities


def _calculate_priorities(mol: Molecule) -> None:
    """
    Calculates atomic priorities based on MolBar electron densities.
    
    The function retrieves the electron densities for the molecule using `_get_densities`. It then assigns priorities 
    to each atom by ranking the densities using the `rankdata` function from `scipy.stats`, with ties assigned the 
    smallest rank.
    
    Args:
        mol (Molecule): The molecule object, which contains atomic properties and topology information.
    
    Returns:
        None: The molecule's priorities are updated in-place as a rank vector based on electron densities.
        
    Raises:
        AttributeError: If the molecule lacks required topology information.
        ValueError: If density calculation fails or produces invalid results.
    """
    try:
        # Calculate electron densities
        densities = _get_densities(mol)
        
        # Validate densities
        if len(densities) == 0:
            raise ValueError("No densities calculated - molecule may be empty")
        if not np.all(np.isfinite(densities)):
            raise ValueError("Invalid densities calculated - contains NaN or infinite values")
        
        # Calculate priorities using ranking (method="min" assigns same rank to ties)
        priorities = rankdata(densities, method="min")
        
        # Update molecule with calculated priorities
        mol.priorities = priorities
        
    except Exception as e:
        # Re-raise with more context
        raise ValueError(f"Failed to calculate atomic priorities: {str(e)}") from e
"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

Debug optimizer module for testing and comparison with scipy.optimize.minimize.
This module provides an alternative optimization interface using scipy's Newton-CG
method for debugging and validation purposes.
"""

from typing import Tuple, Optional, List
import numpy as np
from scipy.optimize import minimize

from molbar.utils.molbaropt import MolBarOpt
from molbar.utils.logger import logger


def optimize_fragment_scipy_debug(
    bonds: List[List[int]],
    angles: List[List[int]], 
    dihedrals: List[List[int]],
    repulsion_pairs: List[Tuple[int, int]],
    rij0: List[float],
    alpha0: List[float], 
    theta0: List[float],
    charges: List[float],
    elements: np.ndarray,
    atomic_numbers: np.ndarray,
    masses: np.ndarray,
    coordinates: np.ndarray,
    trajectory_file: Optional[str] = None,
    final_geometry_file: Optional[str] = None,
    verbose: bool = True,
    fragment_id: int = 0
) -> Tuple[bool, float, np.ndarray, int, str]:
    """
    Optimize molecular fragment using scipy.optimize.minimize with Newton-CG method.
    
    This function provides an alternative optimization interface for debugging
    and comparison with the standard MolBarOpt optimizer. It uses scipy's Newton-CG
    method with the same energy, gradient, and Hessian functions as MolBarOpt.
    
    Parameters
    ----------
    bonds : List[List[int]]
        Bond connectivity as list of [atom1, atom2] pairs (0-indexed)
    angles : List[List[int]]
        Angle connectivity as list of [atom1, atom2, atom3] triplets (0-indexed)
    dihedrals : List[List[int]]
        Dihedral connectivity as list of [atom1, atom2, atom3, atom4] quadruplets (0-indexed)
    repulsion_pairs : List[Tuple[int, int]]
        Non-bonded repulsion pairs as list of (atom1, atom2) tuples (0-indexed)
    rij0 : List[float]
        Target bond lengths in Angstrom
    alpha0 : List[float]
        Target bond angles in degrees
    theta0 : List[float]
        Target dihedral angles in degrees
    charges : List[float]
        Charges for electrostatic repulsion
    elements : np.ndarray
        Element symbols for atoms
    atomic_numbers : np.ndarray
        Atomic numbers for atoms
    masses : np.ndarray
        Atomic masses in amu
    coordinates : np.ndarray, shape (n_atoms, 3)
        Initial Cartesian coordinates in Angstrom
    trajectory_file : str, optional
        Path to write optimization trajectory
    final_geometry_file : str, optional
        Path to write final optimized geometry
    verbose : bool, default=True
        Print optimization progress
    fragment_id : int, default=0
        Fragment identifier for logging
        
    Returns
    -------
    converged : bool
        Whether optimization converged successfully
    final_energy : float
        Final energy value
    final_geometry : np.ndarray, shape (n_atoms, 3)
        Final optimized geometry in Angstrom
    n_iterations : int
        Number of optimization iterations performed
    status : str
        Optimization status message
    """
    logger.debug("Using scipy.optimize.minimize with Newton-CG method for debugging")
    
    # Create MolBarOpt instance for energy/gradient/hessian functions
    optimizer = MolBarOpt(
        n_atoms=len(coordinates),
        bonds=bonds, 
        angles=angles, 
        dihedrals=dihedrals, 
        repulsion=repulsion_pairs,
        ideal_bonds=rij0, 
        ideal_angles=alpha0, 
        ideal_dihedrals=theta0, 
        charges=charges,
        k_bonds=1e6, 
        k_angles=4e3, 
        k_dihedrals=2e3,
        elements=elements, 
        atomic_numbers=atomic_numbers,
        masses=masses
    )
    
    optimizer.n_atoms = len(coordinates)
    
    # Define objective functions for scipy
    def energy_func(x_flat: np.ndarray) -> float:
        """Energy function for scipy optimizer."""
        return optimizer.get_energy(x_flat)
    
    def gradient_func(x_flat: np.ndarray) -> np.ndarray:
        """Gradient function for scipy optimizer."""
        return optimizer.get_gradient(x_flat)
    
    def hessian_func(x_flat: np.ndarray) -> np.ndarray:
        """Hessian function for scipy optimizer."""
        return optimizer.get_hessian(x_flat)
    
    def callback_func(xk: np.ndarray) -> None:
        """Callback function for scipy optimizer progress tracking."""
        if verbose:
            energy = energy_func(xk)
            gradient = gradient_func(xk)
            gradient_norm = np.linalg.norm(gradient)
            logger.debug("  Step: Energy = %12.6f, GradNorm = %12.6f", energy, gradient_norm)
        
        if trajectory_file is not None:
            with open(trajectory_file, 'a') as f:
                f.write(f"{len(coordinates)}\n")
                f.write("Debug optimization step\n")
                for elem, coord in zip(elements, xk.reshape((len(coordinates), 3))):
                    f.write(f"{elem} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")
    
    # Flatten coordinates for scipy
    x0 = coordinates.flatten()
    
    # Run scipy optimization
    result = minimize(
        energy_func, 
        x0, 
        method='Newton-CG',
        jac=gradient_func,
        hess=hessian_func,
        callback=callback_func,
        options={
            'disp': verbose,
            'maxiter': 5000,
            'xtol': 1e-6
        }
    )
    
    # Extract results
    convergence = result.success
    final_energy = result.fun
    final_coordinates = result.x.reshape((len(coordinates), 3))
    steps = result.nit
    message = result.message

    # Check gradient convergence
    final_gradient = gradient_func(result.x)
    gradient_norm = np.linalg.norm(final_gradient)
    
    if gradient_norm < 1e5:
        convergence = True
        message += " | Gradient norm below threshold"
    else:
        convergence = False
        message += f" | Gradient norm above threshold: {gradient_norm:.2e}"

    # Write final geometry to file if requested
    if final_geometry_file:
        with open(final_geometry_file, 'w') as f:
            f.write(f"{len(coordinates)}\n")
            f.write(f"Scipy debug optimized fragment {fragment_id+1}\n")
            for elem, coord in zip(elements, final_coordinates):
                f.write(f"{elem} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")
    
    logger.debug("Scipy debug optimization completed: convergence=%s, steps=%d, message='%s'", 
                convergence, steps, message)
    
    return convergence, final_energy, final_coordinates, steps, message
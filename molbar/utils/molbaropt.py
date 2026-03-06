
"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""
import time
from typing import Optional, Tuple, Union, Callable, List
from scipy.linalg import qr
import numpy as np
import molbar.force_field.fortran_ancopt as anc
from molbar.utils.logger import logger
from molbar.utils.symcheck import SymCheck

class MolBarOpt:
    """
    Molecular geometry optimizer using Approximate Normal Coordinates (ANC)
    and line search backtracking.
    
    This optimizer uses approximate normal coordinates derived from Hessian
    eigenvectors (see Pracht et al., J. Chem. Phys. 160, 114110 (2024), doi:10.1063/5.0197592
    for more details)
    
    The optimization step is computed in the ANC basis and scaled by a trust radius.
    The optimal step length is found by line search along the Newton direction in ANC space,
    and transformed back to Cartesian coordinates.

    The optimizer supports both the MolBar force field and custom energy/gradient/
    Hessian functions.
    """
    def __init__(self,
                 # Topology parameters for MolBar force field (optional)
                 n_atoms: Optional[int] = None,
                 bonds: Optional[List] = None,  
                 angles: Optional[List] = None, 
                 dihedrals: Optional[List] = None, 
                 repulsion: Optional[List] = None,
                 ideal_bonds: Optional[List] = None, 
                 ideal_angles: Optional[List] = None, 
                 ideal_dihedrals: Optional[List] = None, 
                 charges: Optional[List] = None,
                 k_bonds: Optional[float] = None, 
                 k_angles: Optional[float] = None, 
                 k_dihedrals: Optional[float] = None,
                 # Custom function parameters (optional)
                 energy_func: Optional[Callable] = None, 
                 gradient_func: Optional[Callable] = None, 
                 hessian_func: Optional[Callable] = None,
                 # General parameters
                 elements: Optional[List[str]] = None,
                 atomic_numbers: Optional[List[int]] = None,
                 masses: Optional[List[float]] = None,
                 trust_radius: float = 0.3, 
                 trust_min: float = 1e-6,
                 e_tol: float = 1e-8,
                 x_tol: float = 1e-3,
                 max_micro_steps: int = 100,
                 max_steps: int = 5000, 
                 _molopt: bool = False) -> None:
        """
        Initialize MolBarOpt optimizer.

        Parameters
        ----------
        n_atoms : int, optional
            Number of atoms in the system
        bonds : list, optional
            Bond connectivity as list of [atom1, atom2] pairs (0-indexed)
        angles : list, optional
            Angle connectivity as list of [atom1, atom2, atom3] triplets (0-indexed)
        dihedrals : list, optional
            Dihedral connectivity as list of [atom1, atom2, atom3, atom4] quadruplets (0-indexed)
        repulsion : list, optional
            Non-bonded repulsion pairs as list of [atom1, atom2] pairs (0-indexed)
        ideal_bonds : list, optional
            Target bond lengths in Angstrom
        ideal_angles : list, optional
            Target bond angles in degrees
        ideal_dihedrals : list, optional
            Target dihedral angles in degrees
        charges : list, optional
            Atomic charges for electrostatic interactions
        k_bonds : float, optional
            Bond force constant (default: 1e6 for MolBar)
        k_angles : float, optional
            Angle force constant (default: 4e3 for MolBar)
        k_dihedrals : float, optional
            Dihedral force constant (default: 2e3 for MolBar)
        energy_func : callable, optional
            Custom energy function: (coords_3d) -> energy
        gradient_func : callable, optional
            Custom gradient function: (coords_3d) -> gradient_3d
        hessian_func : callable, optional
            Custom Hessian function: (coords_3d) -> hessian_matrix
        elements : list of str, optional
            Element symbols for atoms
        atomic_numbers : list of int, optional
            Atomic numbers for atoms
        masses : list of float, optional
            Atomic masses in amu
        trust_radius : float, default=0.3
            Initial trust radius in Angstrom
        trust_min : float, default=1e-6
            Minimum trust radius before convergence in Angstrom
            Minimum trust radius before termination
        g_tol : float, default=1e-3
            Gradient tolerance for convergence
        e_tol : float, default=1e-2
            Energy tolerance for convergence
        x_tol : float, default=1e-3
            Coordinate tolerance for convergence
        max_micro_steps : int, default=1
        max_steps : int, default=5000
            Maximum optimization steps
        _molopt : bool, default=False
            Internal flag for molecule optimization mode
        """ 
        self.n_atoms = n_atoms
        # Store custom functions if provided
        self.custom_energy_func = energy_func
        self.custom_gradient_func = gradient_func
        self.custom_hessian_func = hessian_func
        
        # Determine if using MolBar force field or custom functions
        self.use_molbar_ff = (energy_func is None and gradient_func is None and hessian_func is None)
        
        if self.use_molbar_ff:
            # Initialize MolBar force field parameters
            if any(param is None for param in [bonds, angles, dihedrals, repulsion, 
                                              ideal_bonds, ideal_angles, ideal_dihedrals, 
                                              charges, k_bonds, k_angles, k_dihedrals]):
                raise ValueError("When using MolBar force field, all topology parameters must be provided") 
                
            self.n_bonds = len(bonds)
            self.n_angles = len(angles)
            self.n_dihedrals = len(dihedrals)
            self.n_q = self.n_bonds + self.n_angles + self.n_dihedrals
            bonds = np.asarray(bonds, dtype=np.int32).T
            angles = np.asarray(angles, dtype=np.int32).T
            dihedrals = np.asarray(dihedrals, dtype=np.int32).T
            repulsion = np.asarray(repulsion, dtype=np.int32).T

            self.bonds = np.asfortranarray(bonds) + 1  
            self.ideal_bonds = np.asfortranarray(ideal_bonds, dtype=np.float64)
            self.angles = np.asfortranarray(angles, dtype=np.int32) + 1
            self.ideal_angles = np.asfortranarray(ideal_angles, dtype=np.float64)

            self.dihedrals = np.asfortranarray(dihedrals, dtype=np.int32)+1
            self.dihedral_mask = np.ones(self.n_dihedrals, dtype=bool)  # All dihedrals active
            self.ideal_dihedrals = np.asfortranarray(ideal_dihedrals, dtype=np.float64)

            self.repulsion = np.asfortranarray(repulsion, dtype=np.int32)+1
            self.charges = np.asfortranarray(charges, dtype=np.float64)
            self.k_bonds   = k_bonds
            self.k_angles  = k_angles
            self.k_dihedrals = k_dihedrals
        else:
            # Validate that all three functions are provided if using custom functions
            if not all([energy_func, gradient_func, hessian_func]):
                raise ValueError("When using custom functions, all three (energy_func, gradient_func, hessian_func) must be provided")
            
            # Initialize empty dihedral data for custom functions
            self.n_dihedrals = 0
            self.dihedrals = np.array([]).reshape(0, 4)
            self.dihedral_mask = np.array([], dtype=bool)

        self.masses = np.asarray(masses, dtype=np.float64) if masses is not None else None
        self.trust_radius = trust_radius
        self.trust_min = trust_min
        self.e_tol = e_tol
        self.x_tol = x_tol
        self.max_steps   = max_steps
        self.elements = elements
        self.atomic_numbers = np.asfortranarray(atomic_numbers, dtype=np.int32) if atomic_numbers is not None else None
        self._anc_step_counter = 0
        self.max_micro_steps = max_micro_steps
        self._molopt = _molopt  # Internal flag for MolOpt compatibility
        self.total_engradhess_time = 0.0
        self.total_anc_setup_time = 0.0
        self.total_anc_solve_time = 0.0
        self.total_numpy_time = 0.0
        
        self.hlow = 1e-2
        self.hmax = np.inf

        self.last_distance_matrix = None
        self.last_max_distances = []
        self.energies = []
        self.gradient_norms = []
        self.step_norms = []
        self.trust_radii = []
        self.time = []

    def get_energy(self, x: np.ndarray) -> float:
        """
        Calculate energy for given coordinates.

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Cartesian coordinates (flattened)

        Returns
        -------
        float
            Energy value
        """
        if self.use_molbar_ff:
            geom = np.asfortranarray(x.reshape((self.n_atoms, 3))).T
            start = time.time()
            energy = anc.ancopt_optimizer.get_energy_wrapper(self.n_atoms, geom,
                                self.bonds, self.ideal_bonds,
                                self.angles, self.ideal_angles,
                                self.dihedrals, self.ideal_dihedrals,
                                self.repulsion, self.charges,
                                self.k_bonds, self.k_angles, self.k_dihedrals)
            end = time.time()
            self.total_engradhess_time += (end - start)
            return energy
        else:
            energy = self.custom_energy_func(x.reshape((self.n_atoms, 3)))
            return energy 
    
    def get_gradient(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate gradient for given coordinates.

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Cartesian coordinates (flattened)

        Returns
        -------
        np.ndarray, shape (3*n_atoms,)
            Gradient vector (flattened)
        """
        if self.use_molbar_ff:
            geom = np.asfortranarray(x.reshape((self.n_atoms, 3))).T
            start = time.time()
            gradient = anc.ancopt_optimizer.get_gradient_wrapper(self.n_atoms, geom,
                                self.bonds, self.ideal_bonds,
                                self.angles, self.ideal_angles,
                                self.dihedrals, self.ideal_dihedrals,
                                self.repulsion, self.charges,
                                self.k_bonds, self.k_angles, self.k_dihedrals)
            end = time.time()
            self.total_engradhess_time += (end - start)
            return gradient
        else:
            start = time.time()
            grad_3d = self.custom_gradient_func(x.reshape((self.n_atoms, 3)))
            end = time.time()
            self.total_engradhess_time += (end - start)
            return grad_3d.flatten()
    
    def get_hessian(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate Hessian matrix for given coordinates.

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Cartesian coordinates (flattened)

        Returns
        -------
        np.ndarray, shape (3*n_atoms, 3*n_atoms)
            Hessian matrix
        """
        if self.use_molbar_ff:
            geom = np.asfortranarray(x.reshape((self.n_atoms, 3))).T
            start = time.time()
            hessian = anc.ancopt_optimizer.get_hessian_wrapper(self.n_atoms, geom,
                                self.bonds, self.ideal_bonds,
                                self.angles, self.ideal_angles,
                                self.dihedrals, self.ideal_dihedrals,
                                self.repulsion, self.charges,
                                self.k_bonds, self.k_angles, self.k_dihedrals)
            end = time.time()
            self.total_engradhess_time += (end - start)
            return hessian
        else:
            start = time.time()
            hessian = self.custom_hessian_func(x.reshape((self.n_atoms, 3)))
            end = time.time()
            self.total_engradhess_time += (end - start)
            return hessian 
        
    def optimize(self, 
                 geometry: Union[np.ndarray, List], 
                 trajectory_file: Optional[str] = None, 
                 final_geometry_file: Optional[str] = None, 
                 verbose: bool = True) -> Tuple[bool, float, np.ndarray, int, str]:
        """
        Main optimization driver method.

        Parameters
        ----------
        geometry : np.ndarray or list, shape (n_atoms, 3) or (n_atoms*3,)
            Initial molecular geometry in Angstrom
        trajectory_file : str, optional
            File path to write optimization trajectory
        final_geometry_file : str, optional
            File path to write final optimized geometry
        verbose : bool, default=True
            Print optimization progress information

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
        self.start_opt = time.time()
        self.verbose = verbose
        self.set_n_var(geometry)
        self.print_header()
        if self.n_atoms <= 1:
            if verbose:
                self.print_logger("Single atom or no atoms, nothing to optimize.")
            return True, 0.0, np.asarray(geometry).reshape((self.n_atoms, 3)), 0, "Single atom or no atoms"
        if trajectory_file:
            open(trajectory_file, 'w').close()

        # Initial energy and gradient calculation
        x = np.asarray(geometry, dtype=np.float64).reshape((self.n_atoms*3,))
        self.last_geometry = x.copy()
        energy, gradient, hessian = self._compute_energetics(x, trajectory_file)
        self.energies.append(energy)
        self.gradient_norms.append(np.linalg.norm(gradient))
        self.step_norms.append(0.0)
        self.trust_radii.append(self.trust_radius)
        
        # Main optimization loop
        for n_iter in range(1, self.max_steps + 1):
            duration = time.time() - self.start_opt
            self.time.append(duration)
            self.n_iter = n_iter
            
            # Check convergence (skip on first iteration)
            if n_iter > 1:
                result = self._check_iteration_convergence(energy, gradient, x, n_iter, final_geometry_file, verbose)
                if result is not None:
                    return result
            
            # Take optimization step
            dx, status = self._follow_newton_step(x, energy, gradient, hessian, iteration=n_iter)
            if status == "ACCEPTED":
                # If accepted, update coordinates and compute new energetics
                x += dx
                energy, gradient, hessian = self._compute_energetics(x, trajectory_file)
                gradient_norm = np.linalg.norm(gradient)
                step_norm = np.linalg.norm(dx)
                self.energies.append(energy)
                self.gradient_norms.append(gradient_norm)
                self.step_norms.append(step_norm)
                self.trust_radii.append(self.trust_radius)
            elif self.trust_radius < self.trust_min:
                # If not accepted and trust radius too small, terminate
                return self._handle_trust_radius_convergence(x, energy, gradient, gradient_norm, n_iter, final_geometry_file, verbose)
            else:
                # If not accepted, do not update coordinates, start again with smaller trust radius
                pass
            
            # Log progress
            if verbose:
                self._log_iteration_progress(n_iter, energy, gradient_norm, step_norm, status)
        
        # Maximum steps reached
        return self._handle_max_steps_reached(x, energy, gradient, n_iter, final_geometry_file, verbose)
    
    def _compute_energetics(self, x: np.ndarray, trajectory_file: Optional[str]) -> Tuple[float, np.ndarray, np.ndarray]:
        """Compute energy and gradient for current geometry."""
        start = time.time()
        energy = self.get_energy(x)
        gradient = self.get_gradient(x)
        hessian = self.get_hessian(x)
        end = time.time()
        self.total_engradhess_time += (end - start)

        if trajectory_file:
            self.write_xyz_trajectory(x, energy, trajectory_file)
        
        return energy, gradient, hessian
    
    def get_approximate_normal_coordinates(self, 
                                         x: np.ndarray, 
                                         proj_hessian: np.ndarray) -> None:
        """
        Compute the approximate normal coordinates (ANC) basis from the projected Hessian.
        
        The ANC basis is constructed from the eigenvectors of the projected Hessian,
        excluding the translational and rotational modes. The curvatures (eigenvalues)
        are clamped to be within [hlow, hmax].

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Current Cartesian coordinates (flattened)
        proj_hessian : np.ndarray, shape (3*n_atoms, 3*n_atoms)
            Projected Hessian matrix with T/R modes removed
        """
        start = time.time()
        coordinates = x.reshape((self.n_atoms, 3))
        self.set_n_var(coordinates)
        self._anc_step_counter = 0
        # Robust eigh (tiny diagonal jitter)
        start_numpy = time.time()
        try:
            eps, C = np.linalg.eigh(proj_hessian)
        except np.linalg.LinAlgError:
            return 
        end_numpy = time.time()
        self.total_numpy_time += (end_numpy - start_numpy)

        # Identify RB (soft) modes and exclude them from the ANC basis
        nrt = 5 if self.is_linear else 6
        soft = np.argsort(np.abs(eps))[:nrt]
        eps_wo_soft = eps.copy()
        eps_wo_soft[soft] = 0.0

        # Sort remaining by |eps| (descending)
        order = np.argsort(np.abs(eps_wo_soft))[::-1]
        valid_modes = order[~np.isin(order, soft)]

        # Take the strongest curvatures but NEVER include soft; shrink if needed
        n_eff = min(self.n_var, len(valid_modes))
        if n_eff < self.n_var and self.verbose:
            self.print_logger(f"ANC basis reduced: requested {self.n_var}, available {n_eff} (excluding RB).")
        take = valid_modes[:n_eff]

        # Clamp curvatures and build basis
        lam = np.clip(np.abs(eps[take]), self.hlow, self.hmax)
        B = C[:, take]                 # columns are ANCs
        self.B = B
        hessian_internal = np.diag(lam)

        end = time.time()
        self.total_anc_setup_time += (end - start)
        return hessian_internal

    def _follow_newton_step(self, 
                 x: np.ndarray,
                 energy: float,
                 gradient: np.ndarray, 
                 hessian: np.ndarray,
                 iteration: int = 1) -> Tuple[np.ndarray, str]:
        """
        Perform single ANC optimization step with backtracking line search.
        
        The ANC basis (normal modes) is recalculated every 'max_micro_steps'
        iterations from the eigenvectors of the projected Hessian.
        
        Algorithm:
        1. Project out T/R modes: H_proj = P @ H @ P, g_proj = P @ g
        2. Compute ANC basis from eigenvectors of H_proj
        3. Transform to internal ANC coordinates: g_int = B^T @ g_proj, H_int = B^T @ H_proj @ B
        4. Solve Newton step with line search (trust radius applied): H_int @ dx_int = -g_int
        5. Transform back to Cartesian: dx_cart = B @ dx_int

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Current Cartesian coordinates in Angstrom (flattened)
        energy : float
            Current energy value
        gradient : np.ndarray, shape (3*n_atoms,)
            Current gradient vector in Cartesian coordinates
        hessian : np.ndarray, shape (3*n_atoms, 3*n_atoms)
            Current Hessian matrix in Cartesian coordinates
        iteration : int, default=1
            Current optimization iteration number

        Returns
        -------
        dx_cart : np.ndarray, shape (3*n_atoms,)
            Optimization step in Cartesian coordinates
        status : str
            Line search status message
        """
        coordinates = x.reshape((self.n_atoms, 3))

        if (iteration == 1) or (self._anc_step_counter >= self.max_micro_steps):
            # Project out T/R from Hessian and gradient
            proj_matrix = self.get_proj_matrix(
                coordinates
            )
            if proj_matrix is not None:
                self.proj_matrix = proj_matrix
            hessian_proj = self.proj_matrix @ hessian @ self.proj_matrix.T
            gradient_proj = self.proj_matrix @ gradient
            hessian_internal = self.get_approximate_normal_coordinates(coordinates, hessian_proj)
            gradient_internal = self.B.T @ gradient_proj
            self._anc_step_counter = 0
        else:
            # Reuse existing ANC basis and projection matrix
            hessian_proj = self.proj_matrix @ hessian @ self.proj_matrix.T
            gradient_proj = self.proj_matrix @ gradient
            hessian_internal = self.B.T @ hessian_proj @ self.B
            gradient_internal = self.B.T @ gradient_proj
            self._anc_step_counter += 1

        start = time.time()
        dx_internal, status = self._find_best_step_length(
            x, gradient_internal, hessian_internal, 
            energy_current=energy)
        self.total_anc_solve_time += (time.time() - start)

        # Back to Cartesians
        dx_cartesian = self.B @ dx_internal
        step_norm = np.linalg.norm(dx_cartesian)

        if status == "ACCEPTED":
            # Increase trust radius if step was good
            if step_norm > 0.8 * self.trust_radius:
                    self.trust_radius = self.trust_radius * 1.5
            return dx_cartesian, status
        else:
            # Reject step and reduce trust radius
            self.trust_radius *= 0.8
            status = "REJECTED"
            return None, status

    def _find_best_step_length(self, 
                                x: np.ndarray, 
                                g_internal: np.ndarray, 
                                hess_internal: np.ndarray,
                                energy_current: float,
                                alpha_init: float = 1.0,
                                rho: float = 0.5,
                                c: float = 1e-4,
                                max_iter: int = 100) -> Tuple[np.ndarray, str]:
        """
        Backtracking line search along Newton direction with Armijo condition.
        
        Solves H @ dx = -g for the Newton direction, applies trust radius constraint,
        then performs backtracking until the Armijo condition is satisfied:
        E(x + alpha*dx) <= E(x) + c*alpha*g^T*dx
        
        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Current Cartesian coordinates in Angstrom (flattened)
        g_internal : np.ndarray, shape (n_internal,)
            Gradient in internal ANC coordinates
        hess_internal : np.ndarray, shape (n_internal, n_internal)
            Hessian in internal ANC coordinates
        energy_current : float
            Energy at current position
        alpha_init : float, default=1.0
            Initial step length multiplier
        rho : float, default=0.5
            Step size reduction factor per iteration (0 < rho < 1)
        c : float, default=1e-4
            Armijo condition parameter for sufficient decrease
        max_iter : int, default=100
            Maximum number of backtracking iterations
        
        Returns
        -------
        dx_internal : np.ndarray, shape (n_internal,)
            Accepted step in internal coordinates
        status : str
            Status message: "ACCEPTED", "FAILED, ZERO GRADIENT", 
            "SMALL STEP, STEEPEST DESCENT", or "MAX ITER, REDUCED STEP"
        """
        gradient_norm = np.linalg.norm(g_internal)
        # Compute Newton direction in internal coordinates
        start = time.time()
        try:
            # Option 1 Solve: H * dx = -g
            dx_internal = np.linalg.solve(hess_internal, -g_internal)
        except np.linalg.LinAlgError:
            # If Hessian is singular, use gradient descent direction
            if gradient_norm > 1e-10:
                dx_internal = -g_internal / gradient_norm * self.trust_radius
            else:
                return np.zeros_like(g_internal), "FAILED, ZERO GRADIENT"
        end = time.time()
        self.total_numpy_time += (end - start)
            
        # Scale step to trust radius if needed
        internal_step_norm = np.linalg.norm(dx_internal)
        if internal_step_norm > self.trust_radius:
            dx_internal *= (self.trust_radius / internal_step_norm)
            internal_step_norm = self.trust_radius

        # Check if direction is a descent direction
        directional_derivative = g_internal @ dx_internal
        if directional_derivative >= 0:
            # Not a descent direction, use steepest descent instead
            if gradient_norm > 1e-10:
                dx_internal = -g_internal / gradient_norm * self.trust_radius
                directional_derivative = g_internal @ dx_internal
            else:
                return np.zeros_like(g_internal), "FAILED, ZERO GRADIENT"
        # Backtracking line search
        alpha = alpha_init
        for i in range(max_iter):
            # Compute trial step in Cartesian coordinates
            dx_cartesian_trial = self.B @ (alpha * dx_internal)
            x_trial = x + dx_cartesian_trial
            energy_trial = self.get_energy(x_trial)

            # Armijo condition check
            armijo_threshold = energy_current + c * alpha * directional_derivative
            if energy_trial <= armijo_threshold:
                # Accept step
                return alpha * dx_internal, "ACCEPTED"
            # Reduce step size
            alpha *= rho
            if alpha < 1e-10:
                # Step size too small, return steepest descent
                if gradient_norm > 1e-10:
                    return -g_internal / gradient_norm * min(self.trust_radius, np.inf), "SMALL STEP, STEEPEST DESCENT"
                else:
                    return np.zeros_like(g_internal), "FAILED, ZERO GRADIENT"
        # Max iterations reached, return reduced step
        return alpha * dx_internal, "MAX ITER, REDUCED STEP"
    
    def get_proj_matrix(
        self,
        coords: np.ndarray
    ) -> np.ndarray:
        """
        Construct projection matrix to remove translation and rotation modes.
        
        Builds translation and rotation vectors with unit mass weighting,
        orthonormalizes them via QR decomposition, and constructs the
        projection matrix P = I - QQ^T.

        Parameters
        ----------
        coords : np.ndarray, shape (n_atoms, 3)
            Cartesian coordinates in Angstrom

        Returns
        -------
        projection_matrix : np.ndarray, shape (3*n_atoms, 3*n_atoms)
            Projection matrix P = I - QQ^T that removes T/R modes
        """
        n_atoms = coords.shape[0]
        nat3 = 3 * n_atoms

        # --- center at COM ---
        com = np.average(coords, axis=0)
        coords_cm = coords - com

        # --- build translational + rotational vectors ---
        F = np.zeros((nat3, 6), dtype=float)

        # Translations (unit mass-weighted)
        for i in range(n_atoms):
            for j in range(3):
                F[3*i + j, j] = 1.

        # Rotations (unit mass-weighted)
        for i in range(n_atoms):
            x, y, z = coords_cm[i]
            # Rx
            F[3*i + 0, 3] = 0.0
            F[3*i + 1, 3] = -z
            F[3*i + 2, 3] =  y 
            # Ry
            F[3*i + 0, 4] =  z 
            F[3*i + 1, 4] = 0.0
            F[3*i + 2, 4] = -x 
            # Rz
            F[3*i + 0, 5] = -y 
            F[3*i + 1, 5] =  x
            F[3*i + 2, 5] = 0.0

        # --- drop axial rotation for linear molecule ---
        if self.is_linear:
            inertia_tensor = np.zeros((3, 3))
            for i, (x, y, z) in enumerate(coords_cm):
                m_i = self.masses[i]
                inertia_tensor += m_i * np.array([[y*y + z*z,   -x*y,       -x*z],
                                                [  -x*y,     x*x + z*z,   -y*z],
            
                                            [  -x*z,       -y*z,     x*x + y*y]])
            try:
                start = time.time()
                w, U = np.linalg.eigh(inertia_tensor)
                end = time.time()
                self.total_numpy_time += (end - start)
            except np.linalg.LinAlgError:
                return None
            axis = U[:, np.argmin(w)]
            axes = np.eye(3)
            drop = 3 + int(np.argmax([abs(axis @ axes[0]),
                                    abs(axis @ axes[1]),
                                    abs(axis @ axes[2])]))
            F = np.delete(F, drop, axis=1)

        # --- orthonormalize (Euclidean) ---
        
        Q, _ = qr(F, mode='economic')
        norms = np.linalg.norm(Q, axis=0)
        valid = norms > 1e-12
        Q = Q[:, valid]
        if Q.size == 0:
            # Degenerate case: no projection
            return None
        
        # --- symmetric projection ---
        P = np.eye(nat3) - Q @ Q.T
        return P
    
    def set_n_var(self, coordinates: np.ndarray, decimal: int = 1) -> None:
        """
        Determine number of variables and if molecule is linear.
        
        It computes the moments of inertia to check for linearity.
        If masses are provided, they are used; otherwise, unit masses are assumed.
        Linearity is the case if the smallest moment of inertia is close to zero
        and the other two are nearly equal.

        Parameters
        ----------
        coordinates : np.ndarray, shape (n_atoms, 3)
            Cartesian coordinates of the molecule
        decimal : int, default=1
            Decimal precision for rounding moments of inertia
        """

        if self.n_atoms == 2:
            self.n_var = 1 # Linear molecule with 2 atoms has 1 variable
            self.is_linear = True
        elif self.n_atoms == 1:
            self.n_var = 0
            self.is_linear = True
        else:
            if self.masses is not None:
                symcheck = SymCheck(coordinates, self.masses)
                I_a, I_b, I_c = sorted(symcheck.return_moments_of_inertia())
                I_a = np.round(I_a, decimals=decimal)
                I_b = np.round(I_b, decimals=decimal)
                I_c = np.round(I_c, decimals=decimal)
                self.is_linear = (I_a < I_b) and (I_a < I_c) and np.isclose(I_b, I_c) and np.isclose(I_a, 0.0)
            else:
                # Use unit masses if not provided
                unit_masses = np.ones(self.n_atoms)
                symcheck = SymCheck(coordinates, unit_masses)
                I_a, I_b, I_c = sorted(symcheck.return_moments_of_inertia())
                I_a = np.round(I_a, decimals=decimal)
                I_b = np.round(I_b, decimals=decimal)
                I_c = np.round(I_c, decimals=decimal)
                self.is_linear = (I_a < I_b) and (I_a < I_c) and np.isclose(I_b, I_c) and np.isclose(I_a, 0.0)
            self.n_var = 3*self.n_atoms - (5 if self.is_linear else 6)

    def _check_convergence(self, energy, x):
        """
        Check for convergence on energy and change in geometry.
        """
        if self._check_energy_convergence(energy):
            return True, "Energy near zero."
        
        geometry = x.reshape((self.n_atoms, 3))
        distance_matrix = np.linalg.norm(geometry[:, np.newaxis, :] - geometry[np.newaxis, :, :], axis=-1)
        
        if self.last_distance_matrix is not None:
            distance_diff = np.max(np.abs(distance_matrix - self.last_distance_matrix))  # Added abs() for safety
            self.last_max_distances.append(distance_diff)
        
        # Check if last 5 steps show convergence
        if len(self.last_max_distances) >= 5:
            if all(dev < self.x_tol for dev in self.last_max_distances[-5:]):  # Use self.x_tol instead of hardcoded value
                max_dev = max(self.last_max_distances[-5:])
                return True, f"Geometry convergence: max distance change {max_dev:.2e} Å < {self.x_tol:.2e} Å over last 5 steps"
            # Keep only last 5 for memory efficiency
            self.last_max_distances = self.last_max_distances[-5:]
        
        self.last_distance_matrix = distance_matrix
        return False, ""
    
    def _check_energy_convergence(self, energy):
        if energy < self.e_tol:
            return True
        return False

    def _handle_trust_radius_convergence(self, x, energy, gradient, gradient_norm, n_iter, final_geometry_file, verbose):
        """Handle convergence due to trust radius becoming too small."""
        if final_geometry_file:
            self.write_final_geometry(x, energy, final_geometry_file)
        if verbose:
            self.last_message(energy, gradient, n_iter, True, message="Converged with small trust radius. Final gradient norm: {:.2e}".format(gradient_norm))
        return True, energy, x.reshape((self.n_atoms, 3)), n_iter, "Converged with small trust radius. Final gradient norm: {:.2e}".format(gradient_norm)
    
    def _log_iteration_progress(self, n_iter: int, energy: float, gradient_norm: float, step_norm: float, status: str) -> None:
        """Log progress for current iteration."""
        self.print_logger(f"{n_iter:>4} {energy:>14.6e} {gradient_norm:>12.6e} {step_norm:>12.6e} {self.trust_radius:>12.3f} {status:>10}")
    
    def _handle_max_steps_reached(self, x, energy, gradient, n_iter, final_geometry_file, verbose):
        """Handle case where maximum steps are reached without convergence."""
        if verbose:
            self.last_message(energy, gradient, n_iter, False, message="Did not converge within max steps.")
        if final_geometry_file:
            self.write_final_geometry(x, energy, final_geometry_file)
        return False, energy, x.reshape((self.n_atoms, 3)), self.max_steps, "Did not converge within max steps"
    

    def write_xyz_trajectory(self, x: np.ndarray, energy: float, trajectory_file: str) -> None:
        """
        Write current geometry to XYZ trajectory file.

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Cartesian coordinates (flattened)
        energy : float
            Current energy value
        trajectory_file : str
            Path to trajectory file
        """
        geom = np.asarray(x.reshape((self.n_atoms, 3)))

        centered_geom = geom - np.mean(geom, axis=0)
        
        with open(trajectory_file, 'a') as f:
            f.write(f"{self.n_atoms}\n")
            f.write(f"energy: {energy:.8f}\n")
            for i, atom in enumerate(self.elements):
                f.write(f"{atom:2s} {centered_geom[i,0]:12.6f} {centered_geom[i,1]:12.6f} {centered_geom[i,2]:12.6f}\n")

    def write_final_geometry(self, x: np.ndarray, energy: float, output_file: str) -> None:
        """
        Write final optimized geometry to file.

        Parameters
        ----------
        x : np.ndarray, shape (3*n_atoms,)
            Final Cartesian coordinates (flattened)
        energy : float
            Final energy value
        output_file : str
            Path to output file
        """
        geom = np.asarray(x.reshape((self.n_atoms, 3)))
        
        with open(output_file, 'w') as f:
            f.write(f"{self.n_atoms}\n")
            f.write(f"Final optimized geometry, energy: {energy:.8f}\n")
            for i, atom in enumerate(self.elements):
                f.write(f"{atom:2s} {geom[i,0]:12.6f} {geom[i,1]:12.6f} {geom[i,2]:12.6f}\n")

    def last_message(self, energy: float, gradient: np.ndarray, n_iter: int, success: bool, message: str = "Converged") -> None:
        """
        Print final optimization summary message.

        Parameters
        ----------
        energy : float
            Final energy value
        gradient : np.ndarray
            Final gradient vector
        n_iter : int
            Number of iterations performed
        success : bool
            Whether optimization was successful
        message : str, default="Converged"
            Status message
        """
        self.print_logger("-" * 80)
        self.print_logger("=" * 80)
        if success:
            self.print_logger(f"MolBarOpt optimization converged in {n_iter} steps:")
            self.print_logger(f"Reason for convergence: {message}")
        else:
            self.print_logger(f"MolBarOpt optimization did NOT converge in {n_iter} steps")
            self.print_logger(f"Reason for termination: {message}")
        duration = time.time() - self.start_opt
        self.print_logger("Total wall time for optimization: {:.5f} s".format(duration))
        self.print_logger("Total wall time for energy/grad/hessian calculation: {:.5f} s ({:.1f}%)".format(self.total_engradhess_time,
                                                                                      (self.total_engradhess_time / duration * 100 if duration > 0 else 0.0)))
        self.print_logger("Total wall time for ANC setup: {:.5f} s ({:.1f}%)".format(self.total_anc_setup_time,
                                                                                      (self.total_anc_setup_time / duration * 100 if duration > 0 else 0.0)))
        self.print_logger("Total wall time for line search: {:.5f} s ({:.1f}%)".format(self.total_anc_solve_time,
                                                                                      (self.total_anc_solve_time / duration * 100 if duration > 0 else 0.0)))
        self.print_logger("Total wall time for linear algebra in Numpy: {:.5f} s ({:.1f}%)".format(self.total_numpy_time,
                                                                                      (self.total_numpy_time / duration * 100 if duration > 0 else 0.0)))
        self.print_logger("=" * 80)
        self.print_logger(f"Final energy: {energy:.8f}")
        self.print_logger(f"Final gradient norm: {np.linalg.norm(gradient):.2e}")
        self.print_logger("=" * 80)

    
    def _check_iteration_convergence(self, 
                                   energy: float, 
                                   gradient: np.ndarray, 
                                   x: np.ndarray, 
                                   n_iter: int, 
                                   final_geometry_file: Optional[str], 
                                   verbose: bool) -> Optional[Tuple[bool, float, np.ndarray, int, str]]:
        """Check convergence criteria at start of iteration."""
        converged, message = self._check_convergence(energy, x)
        if converged:
            if final_geometry_file:
                self.write_final_geometry(x, energy, final_geometry_file)
            if verbose:
                self.last_message(energy, gradient, n_iter-1, True, message=message)
            return True, energy, x.reshape((self.n_atoms, 3)), n_iter-1, message
        return None
    

    def print_logger(self, string: str) -> None:
        """
        Print a message to the logger.

        Parameters
        ----------
        string : str
            Message to print/log
        """
        if self._molopt:
            print(string)
        else:
            logger.debug(string)
    
    def print_header(self) -> None:
        """
        Print optimization header with optimizer information.
        """
        if self.verbose:
            self.print_logger("=" * 80)
            self.print_logger("            MolBar Geometry Optimization")
            self.print_logger("=" * 80)
            self.print_logger("Optimizer: MolBarOpt (Approximate Normal Coordinates with Line Search - Backtracking)")
            self.print_logger("Coordinate system: Internal")
            self.print_logger(f"Force field: {'MolBar' if self.use_molbar_ff else 'Custom functions'}")
            self.print_logger("=" * 80)
            self.print_logger("Step   Energy        ||grad||     ||Δx||       Trust Radius     Status")
            self.print_logger("-" * 80)
    
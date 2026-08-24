"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import os
import sys
import time
import argparse
from molbar.utils.molbaropt import MolBarOpt

__main__ = False

def optimize_geometry(file=None, geometry=None, elements=None,
                     energy_func=None, gradient_func=None, hessian_func=None,
                     custom_bonds=None, custom_angles=None, custom_dihedrals=None,
                     k_bonds=1e6, k_angles=4e3, k_dihedrals=2e3,
                     masses=None,
                     trajectory_file="optimized_trajectory.xyz",
                     final_geometry_file="optimized_geometry.xyz",
                     trust_radius=0.3,
                     x_tol=1e-3,
                     e_tol=1e-2,
                     max_steps=1000,
                     max_micro_steps=100,
                     verbose=True):
    """
    Utility function for geometry optimization using the MolBarOpt optimizer.
    
    Parameters:
    -----------
    file : str, optional
        Path to input XYZ file
    geometry : np.ndarray, optional
        Initial geometry coordinates (n_atoms x 3)
    elements : list, optional
        List of element symbols
    energy_func : callable, optional
        Function that takes geometry and returns energy
    gradient_func : callable, optional  
        Function that takes geometry and returns gradient
    hessian_func : callable, optional
        Function that takes geometry and returns hessian
    custom_bonds : list of dict, optional
        User-defined bond terms applied on top of the MolBar force field, as
        [{"atoms": [i, j], "distance": r0_in_angstrom}, ...] with 0-indexed atoms.
        A term whose atoms match a derived one replaces its target value; a term
        for an atom pair without a bond is added. Every other term is untouched.
        Cannot be combined with energy_func/gradient_func/hessian_func.
    custom_angles : list of dict, optional
        As custom_bonds, with [{"atoms": [i, j, k], "angle": a0_in_degrees}, ...].
        The middle atom is the vertex.
    custom_dihedrals : list of dict, optional
        As custom_bonds, with [{"atoms": [i, j, k, l], "dihedral": d0_in_degrees}, ...].
    k_bonds : float
        Force constant applied to all bond terms
    k_angles : float
        Force constant applied to all angle terms
    k_dihedrals : float
        Force constant applied to all dihedral terms
    masses : np.ndarray, optional
        Atomic masses for moment of inertia calculations
    trajectory_file : str
        Path to write optimization trajectory
    final_geometry_file : str
        Path to write final optimized geometry
    trust_radius : float
        Initial trust radius for optimization
    g_tol : float
        Gradient convergence tolerance
    x_tol : float
        Coordinate convergence tolerance
    e_tol : float
        Energy convergence tolerance
    max_steps : int
        Maximum number of optimization steps
    max_micro_steps : int
        Maximum number of micro iterations per step
    verbose : bool
        Whether to print optimization progress
        
    Returns:
    --------
    tuple : (converged, final_energy, final_geometry, n_steps, duration, message)
        
    Example:
    --------
    >>> # With custom functions
    >>> def my_energy(geom):
    ...     return np.sum(geom**2)  # Simple harmonic potential
    >>> def my_gradient(geom):
    ...     return 2.0 * geom
    >>> def my_hessian(geom):
    ...     return 2.0 * np.eye(geom.size).reshape(3*len(geom), 3*len(geom))
    >>> 
    >>> geometry = np.random.randn(5, 3)  # 5 atoms, random positions
    >>> elements = ['C', 'H', 'H', 'H', 'H']
    >>> converged, energy, final_geom, steps, duration, msg = optimize_geometry(
    ...     geometry=geometry, elements=elements,
    ...     energy_func=my_energy, gradient_func=my_gradient, hessian_func=my_hessian)
    >>>
    >>> # With the MolBar force field, retargeting one bond to drive a bond
    >>> # formation while the rest of the force field stays as derived:
    >>> converged, *_ = optimize_geometry(
    ...     file="reactant.xyz",
    ...     custom_bonds=[{"atoms": [2, 16], "distance": 1.55}],
    ...     custom_angles=[{"atoms": [1, 2, 16], "angle": 109.5}])
    """
    from molbar.molecule.molecule import Molecule

    if verbose:
        print("""
            ███╗   ███╗ ██████╗ ██╗     ██████╗  █████╗ ██████╗ 
            ████╗ ████║██╔═══██╗██║     ██╔══██╗██╔══██╗██╔══██╗
            ██╔████╔██║██║   ██║██║     ██████╔╝███████║██████╔╝
            ██║╚██╔╝██║██║   ██║██║     ██╔══██╗██╔══██║██╔══██╗
            ██║ ╚═╝ ██║╚██████╔╝███████╗██████╔╝██║  ██║██║  ██║
            ╚═╝     ╚═╝ ╚═════╝ ╚══════╝╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝
            
                ██████╗ ██████╗ ████████╗██╗███╗   ███╗██╗███████╗███████╗██████╗ 
                ██╔═══██╗██╔══██╗╚══██╔══╝██║████╗ ████║██║╚══███╔╝██╔════╝██╔══██╗
                ██║   ██║██████╔╝   ██║   ██║██╔████╔██║██║  ███╔╝ █████╗  ██████╔╝
                ██║   ██║██╔═══╝    ██║   ██║██║╚██╔╝██║██║ ███╔╝  ██╔══╝  ██╔══██╗
                ╚██████╔╝██║        ██║   ██║██║ ╚═╝ ██║██║███████╗███████╗██║  ██║
                ╚═════╝ ╚═╝        ╚═╝   ╚═╝╚═╝     ╚═╝╚═╝╚══════╝╚══════╝╚═╝  ╚═╝
        
        ================================================================================
        |                           MolBar Geometry Optimizer                           |
        |                         Author: Nils van Staalduinen                          |
        |                                                                               |
        |  Algorithm: MolBarOpt                                                         |
        |  Class for performing geometry optimization using the MolBarOpt algorithm.    |
        |  Uses Approximate Normal Coordinates (ANC) with line search and backtracking. |
        |                                                                               |
        |  MolBar:                                                                      |
        |  Nils van Staalduinen, Christoph Bannwarth, Digital Discovery,2024,3,2298-2319| 
        |  https://doi.org/10.1039/D4DD00208C                                           |
        |                                                                               | 
        |  For ANC Basis:                                                               |
        |  Pracht et al., J. Chem. Phys. 160, 114110 (2024)                             |
        |  https://doi.org/10.1063/5.0197592                                            |
        |                                                                               |
        |                                                                               |                        
        ================================================================================
        """)

        # Print all settings
        print("Optimization settings:")
        print(f"  Input file: {file}")
        print(f"  Output file: {final_geometry_file}")
        print(f"  Trajectory file: {trajectory_file}")
        print(f"  Trust radius: {trust_radius}")
        print(f"  Coordinate tolerance: {x_tol}")
        print(f"  Energy tolerance: {e_tol}")
        print(f"  Maximum steps: {max_steps}")
        print(f"  Maximum micro steps: {max_micro_steps}")
        print()

    custom_terms = (custom_bonds, custom_angles, custom_dihedrals)
    if any(term is not None for term in custom_terms) and any(
        func is not None for func in (energy_func, gradient_func, hessian_func)
    ):
        raise ValueError(
            "custom_bonds/custom_angles/custom_dihedrals modify the MolBar force field "
            "and cannot be combined with a custom energy_func/gradient_func/hessian_func."
        )

    if file is not None and geometry is None and elements is None:
        mol = Molecule(filepath=file)
        geometry = mol.coordinates
        elements = mol.elements
    elif geometry is not None and  elements is not None and file is None:
        mol = Molecule(coordinates=geometry, elements=elements)
    else:
        raise ValueError("Either provide a file or both geometry and elements, but not both or neither.")
    if energy_func is None or gradient_func is None or hessian_func is None:
        
        from molbar.topology.topology import _define_bonds
        from molbar.geometry.geometry import _classify_geometries
        from molbar.topology.rings import _find_rings
        from molbar.topology.wbo import _analyze_rigid_bonds
        from molbar.constraints.bond_constraints import _define_bond_constraints
        from molbar.constraints.geometry_constraints import _define_geometry_constraints
        from molbar.constraints.ring_constraints import _define_ring_constraints
        from molbar.constraints.double_bond_constraints import _define_double_bond_constraints
        from molbar.constraints.allene_constraints import _define_allene_bond_constraints
        from molbar.constraints.custom_terms import _apply_custom_terms

        _define_bonds(mol)
        _find_rings(mol)
        _classify_geometries(mol, mol.cn_matrix)
        _analyze_rigid_bonds(mol)
        _define_bond_constraints(mol)
        _define_geometry_constraints(mol)
        _define_ring_constraints(mol)
        _define_double_bond_constraints(mol)
        _define_allene_bond_constraints(mol)

        # Let user-defined terms override the derived ones; must run last.
        changes = _apply_custom_terms(mol, custom_bonds, custom_angles, custom_dihedrals)

        rij0 = [bond["distance"] for bond in mol.bond_constraints]
        bonds = [[bond["nodes"]] for bond in mol.bond_constraints]

        angles = [[angle["nodes"]] for angle in mol.angle_constraints]
        alpha0 = [angle["angle"] for angle in mol.angle_constraints]

        dihedrals = [[dihedral["nodes"]] for dihedral in mol.dihedral_constraints]
        theta0 = [dihedral["dihedral"] for dihedral in mol.dihedral_constraints]

        repulsion_pairs = [(i,j) for i in range(mol.n_atoms) for j in range(mol.n_atoms) if j > i]
        charges = [1e2]*len(repulsion_pairs)
        print(f"Defined {len(bonds)} bond constraints, {len(angles)} angle constraints, {len(dihedrals)} dihedral constraints, and {len(repulsion_pairs)} repulsion pairs.")
        for term_type, (n_overridden, n_added) in changes.items():
            if n_overridden or n_added:
                print(f"  User-defined {term_type}: {n_overridden} overridden, {n_added} added.")
        optimizer = MolBarOpt(mol.n_atoms, bonds, angles, dihedrals, repulsion_pairs,
                    rij0, alpha0, theta0, charges,
                    k_bonds=k_bonds, k_angles=k_angles, k_dihedrals=k_dihedrals,
                    elements=mol.elements, 
                    atomic_numbers=mol.atomic_numbers,
                    masses=mol.masses,
                    trust_radius=trust_radius,
                    e_tol=e_tol,
                    x_tol=x_tol,
                    max_steps=max_steps,
                    max_micro_steps=max_micro_steps,
                    _molopt=True
                    )
       
    else:
        # Create optimizer with custom functions
        optimizer = MolBarOpt(
            n_atoms=mol.n_atoms,
            energy_func=energy_func,
            gradient_func=gradient_func, 
            hessian_func=hessian_func,
            elements=elements,
            atomic_numbers=mol.atomic_numbers,
            masses=masses,
            trust_radius=trust_radius,
            e_tol=e_tol,
            x_tol=x_tol,
            max_steps=max_steps,
            max_micro_steps=max_micro_steps,
            _molopt=True
        )

    start_time = time.time()
    converged, final_energy, final_geometry, steps, message = optimizer.optimize(geometry, trajectory_file, final_geometry_file, verbose)
    end_time = time.time()
    return converged, final_energy, final_geometry, steps, end_time - start_time, message

def main():
    # Parse arguments first to get optimizer choice
    parser = argparse.ArgumentParser(
        description="Optimize molecular geometry using MolBar's geometry optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Example usage:
        python optimizer.py input.xyz --output optimized.xyz --trajectory trajectory.xyz 
                            --trust-radius 0.3 --max-steps 1000 --x-tol 1e-3 --e-tol 1e-2
        """,
        add_help=True
    )
    
    parser.add_argument('input_file', help='Input XYZ file with initial geometry')
    parser.add_argument('--output', default='optimized_geometry.xyz',
                       help='Output file for final geometry (default: optimized_geometry.xyz)')
    parser.add_argument('--trajectory', default='optimized_trajectory.xyz',
                       help='File to write optimization trajectory (default: optimization_trajectory.xyz)')
    parser.add_argument('--trust-radius', type=float, default=0.3,
                       help='Initial trust radius (default: 0.3)')
    parser.add_argument('--x-tol', type=float, default=1e-2,
                       help='Coordinate convergence tolerance (default: 1e-3)')
    parser.add_argument('--e-tol', type=float, default=1e-4,
                       help='Energy convergence tolerance (default: 1e-2)')
    parser.add_argument('--max-steps', type=int, default=1000,
                       help='Maximum number of optimization steps (default: 1000)')
    parser.add_argument('--max-micro-steps', type=int, default=100,
                       help='Maximum number of micro iterations per step (default: 100)')

    args = parser.parse_args()


    global __main__
    __main__ = True  # To control logger output
    
    # Check if input file exists
    if not os.path.isfile(args.input_file):
        print(f"Error: Input file '{args.input_file}' not found.")
        sys.exit(1)

    
    # Run optimization
    converged, final_energy, final_geometry, n_steps, duration, message = optimize_geometry(
        file=args.input_file,
        trust_radius=args.trust_radius,
        x_tol=args.x_tol,
        e_tol=args.e_tol,
        max_steps=args.max_steps,
        max_micro_steps=args.max_micro_steps,
        trajectory_file=args.trajectory,
        final_geometry_file=args.output,
        verbose=True
    )
    
    print()
    print("================================================================================")
    print("OPTIMIZATION RESULTS")
    print("================================================================================")
    if converged:
        print(f"Converged: Yes (in {duration:.2f} seconds)")
    else:
        print(f"Converged: No (in {duration:.2f} seconds): {message})")

    print(f"Steps taken: {n_steps}")
    print(f"Final energy: {final_energy:.8f}")
    print(f"Trajectory written to: {args.trajectory}")
    print(f"Final geometry written to: {args.output}")
    
    if not converged:
        print("")
        print("")
        print("================================================================================")
        print("| WARNING: Optimization did not converge!                                       |")
        print("| Thank you for using MolBar Optimizer!                                         |")                      
        print("================================================================================")
        sys.exit(1)
    else:
        print("")
        print("")
        print("================================================================================")
        print("| Optimizer converged successfully!                                            |")
        print("| Thank you for using MolBar Optimizer!                                        |")                      
        print("================================================================================")

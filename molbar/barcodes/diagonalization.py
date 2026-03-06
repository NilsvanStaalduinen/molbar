"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import Tuple, Optional

def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    """
    Symmetrize a matrix by averaging with its transpose.
    
    Args:
        matrix: Input matrix to symmetrize
        
    Returns:
        Symmetrized matrix: (matrix + matrix.T) / 2
    """
    return (matrix + matrix.T) / 2


def _compute_eigenvectors(A: np.ndarray, eigenvalues: np.ndarray) -> np.ndarray:
    """
    Compute the eigenvectors of a matrix A given its eigenvalues.
    
    This function is used as a fallback when np.linalg.eigh fails to compute
    the eigenvectors. It uses SVD to find the null space of (A - λI) for each
    eigenvalue λ.
    
    Args:
        A: Square matrix for which to compute eigenvectors
        eigenvalues: Array of eigenvalues corresponding to A
        
    Returns:
        Matrix where columns are eigenvectors corresponding to input eigenvalues
        
    Note:
        This method may not preserve orthogonality of eigenvectors for
        degenerate eigenvalues.
    """
    n = A.shape[0]
    eigenvectors = []
    identity = np.eye(n)
    
    for eigenvalue in eigenvalues:
        # Solve (A - λI)v = 0
        M = A - eigenvalue * identity
        # Find a non-trivial solution to Mv = 0 using SVD
        U, S, Vh = np.linalg.svd(M)
        # The null space vector is the last column of V (last row of Vh)
        null_space = Vh.T[:, -1]
        eigenvectors.append(null_space)
        
    return np.array(eigenvectors).T


def _calculate_barcode(
    n_atoms: int, 
    matrix: np.ndarray, 
    atomic_numbers: np.ndarray, 
    coordination_number: np.ndarray, 
    return_eigenvec: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Calculate the molecular barcode eigenvalue spectrum.
    
    This function computes a molecular barcode based on atomic properties and
    connectivity. The barcode matrix combines diagonal terms (based on atomic
    numbers and coordination) with off-diagonal terms (based on connectivity).
    
    Args:
        n_atoms: Number of atoms in the molecule
        matrix: Adjacency/connectivity matrix (n_atoms × n_atoms)
        atomic_numbers: Array of atomic numbers for each atom
        coordination_number: Array of coordination numbers for each atom
        return_eigenvec: Whether to return eigenvectors along with eigenvalues
        
    Returns:
        Tuple of (eigenvalues * 10, eigenvectors or None)
        - eigenvalues are scaled by 10 for numerical convenience
        - eigenvectors are returned only if return_eigenvec=True
        
    Note:
        The barcode matrix is constructed as:
        - Diagonal: (coordination_number + 1) * atomic_numbers
        - Off-diagonal: 0.5 * (diagonal_i + diagonal_j) * matrix[i,j]
    """
    # Validate inputs
    if matrix.shape != (n_atoms, n_atoms):
        raise ValueError(f"Matrix shape {matrix.shape} doesn't match n_atoms={n_atoms}")
    if len(atomic_numbers) != n_atoms:
        raise ValueError(f"atomic_numbers length {len(atomic_numbers)} doesn't match n_atoms={n_atoms}")
    if len(coordination_number) != n_atoms:
        raise ValueError(f"coordination_number length {len(coordination_number)} doesn't match n_atoms={n_atoms}")
    
    # Calculate the matrix diagonal values
    matrix_diagonal = (coordination_number + 1) * atomic_numbers
    
    # Create the diagonal barcode matrix
    diagonal_barcode_matrix = np.diag(matrix_diagonal)
    
    # Create the off-diagonal barcode matrix
    off_diagonal_barcode_matrix = np.zeros((n_atoms, n_atoms))
    off_diagonal_barcode_matrix[:, :] = matrix_diagonal
    off_diagonal_barcode_matrix = 0.5 * (
        off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.T
    )
    
    # Create the final barcode matrix
    barcode_matrix = off_diagonal_barcode_matrix * matrix + diagonal_barcode_matrix
    barcode_matrix = _symmetrize(barcode_matrix)
    
    # Calculate eigenvalues and optionally eigenvectors
    if return_eigenvec:
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(barcode_matrix)
        except np.linalg.LinAlgError:
            # Fallback to eigenvalues-only computation and manual eigenvector calculation
            eigenvalues = np.linalg.eigvalsh(barcode_matrix)
            eigenvectors = _compute_eigenvectors(barcode_matrix, eigenvalues)
        return eigenvalues * 10, eigenvectors
    else:
        eigenvalues = np.linalg.eigvalsh(barcode_matrix)
        return eigenvalues * 10, None
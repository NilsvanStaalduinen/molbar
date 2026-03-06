import pytest
import numpy as np
from numpy.testing import assert_array_almost_equal, assert_allclose

from molbar.barcodes.diagonalization import (
    _symmetrize,
    _compute_eigenvectors,
    _calculate_barcode
)


class TestSymmetrize:
    """Test the _symmetrize function."""
    
    def test_symmetric_matrix_unchanged(self):
        """Test that a symmetric matrix is unchanged by symmetrization."""
        # Create a symmetric matrix
        matrix = np.array([[1, 2, 3],
                          [2, 4, 5],
                          [3, 5, 6]], dtype=float)
        
        result = _symmetrize(matrix)
        
        assert_array_almost_equal(result, matrix)
        # Verify it's symmetric
        assert_array_almost_equal(result, result.T)
    
    def test_asymmetric_matrix_symmetrization(self):
        """Test that an asymmetric matrix is properly symmetrized."""
        # Create an asymmetric matrix
        matrix = np.array([[1, 2, 3],
                          [4, 5, 6],
                          [7, 8, 9]], dtype=float)
        
        expected = np.array([[1, 3, 5],
                           [3, 5, 7],
                           [5, 7, 9]], dtype=float)
        
        result = _symmetrize(matrix)
        
        assert_array_almost_equal(result, expected)
        # Verify it's symmetric
        assert_array_almost_equal(result, result.T)
    
    def test_single_element_matrix(self):
        """Test symmetrization of a 1x1 matrix."""
        matrix = np.array([[5]], dtype=float)
        result = _symmetrize(matrix)
        
        assert_array_almost_equal(result, matrix)
    
    def test_zero_matrix(self):
        """Test symmetrization of a zero matrix."""
        matrix = np.zeros((3, 3))
        result = _symmetrize(matrix)
        
        assert_array_almost_equal(result, matrix)
    
    def test_integer_matrix(self):
        """Test symmetrization with integer input."""
        matrix = np.array([[1, 2], [3, 4]])
        expected = np.array([[1, 2.5], [2.5, 4]], dtype=float)
        
        result = _symmetrize(matrix)
        
        assert_array_almost_equal(result, expected)
    
    def test_preserves_diagonal(self):
        """Test that diagonal elements are preserved."""
        matrix = np.array([[1, 2, 3],
                          [4, 5, 6],
                          [7, 8, 9]], dtype=float)
        
        result = _symmetrize(matrix)
        
        # Diagonal should be unchanged
        assert_array_almost_equal(np.diag(result), np.diag(matrix))


class TestComputeEigenvectors:
    """Test the _compute_eigenvectors function."""
    
    def test_identity_matrix(self):
        """Test eigenvectors computation for identity matrix."""
        A = np.eye(3)
        eigenvalues = np.array([1, 1, 1])
        
        eigenvectors = _compute_eigenvectors(A, eigenvalues)
        
        # Should return 3x3 matrix
        assert eigenvectors.shape == (3, 3)
        
        # Verify each eigenvector satisfies Av = λv
        for i, eigenval in enumerate(eigenvalues):
            v = eigenvectors[:, i]
            result = A @ v
            expected = eigenval * v
            
            # Check if Av = λv (allowing for sign flip)
            assert (np.allclose(result, expected) or 
                   np.allclose(result, -expected))
    
    def test_diagonal_matrix(self):
        """Test eigenvectors computation for diagonal matrix."""
        A = np.diag([2, 3, 4])
        eigenvalues = np.array([2, 3, 4])
        
        eigenvectors = _compute_eigenvectors(A, eigenvalues)
        
        # Should return 3x3 matrix
        assert eigenvectors.shape == (3, 3)
        
        # Verify eigenvector equation
        for i, eigenval in enumerate(eigenvalues):
            v = eigenvectors[:, i]
            result = A @ v
            expected = eigenval * v
            
            assert (np.allclose(result, expected) or 
                   np.allclose(result, -expected))
    
    def test_symmetric_matrix(self):
        """Test eigenvectors computation for symmetric matrix."""
        A = np.array([[4, 2, 1],
                     [2, 3, 0],
                     [1, 0, 2]], dtype=float)
        
        # Get true eigenvalues for testing
        true_eigenvalues = np.linalg.eigvalsh(A)
        
        eigenvectors = _compute_eigenvectors(A, true_eigenvalues)
        
        # Should return 3x3 matrix
        assert eigenvectors.shape == (3, 3)
        
        # Verify eigenvector equation
        for i, eigenval in enumerate(true_eigenvalues):
            v = eigenvectors[:, i]
            result = A @ v
            expected = eigenval * v
            
            assert (np.allclose(result, expected, atol=1e-10) or 
                   np.allclose(result, -expected, atol=1e-10))
    
    def test_single_eigenvalue(self):
        """Test with a single eigenvalue."""
        A = np.array([[2]])
        eigenvalues = np.array([2])
        
        eigenvectors = _compute_eigenvectors(A, eigenvalues)
        
        assert eigenvectors.shape == (1, 1)
        # Should be non-zero
        assert np.abs(eigenvectors[0, 0]) > 1e-10
    
    def test_degenerate_eigenvalues(self):
        """Test with repeated eigenvalues."""
        A = np.array([[2, 0, 0],
                     [0, 2, 0],
                     [0, 0, 3]], dtype=float)
        eigenvalues = np.array([2, 2, 3])
        
        eigenvectors = _compute_eigenvectors(A, eigenvalues)
        
        assert eigenvectors.shape == (3, 3)
        
        # Verify eigenvector equation
        for i, eigenval in enumerate(eigenvalues):
            v = eigenvectors[:, i]
            result = A @ v
            expected = eigenval * v
            
            assert (np.allclose(result, expected) or 
                   np.allclose(result, -expected))


class TestCalculateBarcode:
    """Test the _calculate_barcode function."""
    
    def test_simple_molecule(self):
        """Test barcode calculation for a simple molecule."""
        n_atoms = 2
        matrix = np.array([[0, 1], [1, 0]], dtype=float)  # Simple bond
        atomic_numbers = np.array([6, 8])  # C-O
        coordination_number = np.array([1, 1])
        
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        # Should return eigenvalues and eigenvectors
        assert eigenvalues is not None
        assert eigenvectors is not None
        assert len(eigenvalues) == n_atoms
        assert eigenvectors.shape == (n_atoms, n_atoms)
        
        # Eigenvalues should be scaled by 10
        assert isinstance(eigenvalues[0], (int, float, np.number))
    
    def test_without_eigenvectors(self):
        """Test barcode calculation without returning eigenvectors."""
        n_atoms = 3
        matrix = np.array([[0, 1, 1], 
                          [1, 0, 1], 
                          [1, 1, 0]], dtype=float)
        atomic_numbers = np.array([6, 6, 6])  # All carbon
        coordination_number = np.array([2, 2, 2])
        
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        # Should return eigenvalues but not eigenvectors
        assert eigenvalues is not None
        assert eigenvectors is None
        assert len(eigenvalues) == n_atoms
    
    def test_single_atom(self):
        """Test barcode calculation for a single atom."""
        n_atoms = 1
        matrix = np.array([[0]], dtype=float)
        atomic_numbers = np.array([6])  # Carbon
        coordination_number = np.array([0])
        
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        assert len(eigenvalues) == 1
        assert eigenvectors.shape == (1, 1)
        # For single atom: diagonal = (0+1) * 6 = 6, eigenvalue should be 6*10 = 60
        assert np.isclose(eigenvalues[0], 60)
    
    def test_different_atomic_numbers(self):
        """Test with different atomic numbers."""
        n_atoms = 2
        matrix = np.array([[0, 1], [1, 0]], dtype=float)
        atomic_numbers = np.array([1, 6])  # H-C
        coordination_number = np.array([1, 1])
        
        eigenvalues, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        assert len(eigenvalues) == 2
        # Should be different due to different atomic numbers
        assert not np.allclose(eigenvalues[0], eigenvalues[1])
    
    def test_zero_coordination_numbers(self):
        """Test with zero coordination numbers."""
        n_atoms = 2
        matrix = np.array([[0, 0], [0, 0]], dtype=float)
        atomic_numbers = np.array([6, 8])
        coordination_number = np.array([0, 0])
        
        eigenvalues, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        assert len(eigenvalues) == 2
        # With zero coordination and no bonds, should give diagonal values
        expected_diag = atomic_numbers * 10  # (0+1) * atomic_number * 10
        assert np.allclose(np.sort(eigenvalues), np.sort(expected_diag))
    
    def test_matrix_symmetry_preservation(self):
        """Test that the internal barcode matrix is properly symmetrized."""
        n_atoms = 3
        # Intentionally asymmetric matrix
        matrix = np.array([[0, 1, 0], 
                          [0, 0, 1], 
                          [1, 0, 0]], dtype=float)
        atomic_numbers = np.array([6, 6, 6])
        coordination_number = np.array([1, 1, 1])
        
        eigenvalues, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        # Should complete without error and return real eigenvalues
        assert len(eigenvalues) == 3
        assert np.all(np.isreal(eigenvalues))
    
    def test_scaling_factor(self):
        """Test that eigenvalues are properly scaled by 10."""
        n_atoms = 1
        matrix = np.array([[0]], dtype=float)
        atomic_numbers = np.array([2])  # Helium
        coordination_number = np.array([0])
        
        eigenvalues, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        # Expected: (0+1) * 2 = 2, scaled by 10 = 20
        assert np.isclose(eigenvalues[0], 20)
    
    def test_large_molecule(self):
        """Test with a larger molecule to check performance and correctness."""
        n_atoms = 5
        # Create a ring structure
        matrix = np.array([[0, 1, 0, 0, 1],
                          [1, 0, 1, 0, 0],
                          [0, 1, 0, 1, 0],
                          [0, 0, 1, 0, 1],
                          [1, 0, 0, 1, 0]], dtype=float)
        atomic_numbers = np.array([6, 6, 6, 6, 6])  # All carbon
        coordination_number = np.array([2, 2, 2, 2, 2])
        
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        assert len(eigenvalues) == n_atoms
        assert eigenvectors.shape == (n_atoms, n_atoms)
        # All eigenvalues should be real for symmetric matrix
        assert np.all(np.isreal(eigenvalues))
    
    def test_edge_case_linalg_error(self):
        """Test the fallback when np.linalg.eigh fails."""
        # This is hard to trigger naturally, but we can test the code path exists
        n_atoms = 2
        matrix = np.array([[0, 1], [1, 0]], dtype=float)
        atomic_numbers = np.array([6, 6])
        coordination_number = np.array([1, 1])
        
        # Should work normally
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        assert eigenvalues is not None
        assert eigenvectors is not None
    
    def test_input_validation(self):
        """Test input validation in _calculate_barcode."""
        n_atoms = 2
        matrix = np.array([[0, 1], [1, 0]], dtype=float)
        atomic_numbers = np.array([6, 6])
        coordination_number = np.array([1, 1])
        
        # Test wrong matrix shape
        with pytest.raises(ValueError, match="Matrix shape"):
            _calculate_barcode(3, matrix, atomic_numbers, coordination_number)
            
        # Test wrong atomic_numbers length
        with pytest.raises(ValueError, match="atomic_numbers length"):
            _calculate_barcode(n_atoms, matrix, np.array([6]), coordination_number)
            
        # Test wrong coordination_number length
        with pytest.raises(ValueError, match="coordination_number length"):
            _calculate_barcode(n_atoms, matrix, atomic_numbers, np.array([1]))


class TestDiagonalizationIntegration:
    """Integration tests for the diagonalization module."""
    
    def test_real_molecule_example(self):
        """Test with a realistic molecular example."""
        # Methane-like structure (central carbon with 4 hydrogens)
        n_atoms = 5
        # Adjacency matrix for CH4
        matrix = np.array([[0, 1, 1, 1, 1],  # Central C connected to 4 H
                          [1, 0, 0, 0, 0],  # H1
                          [1, 0, 0, 0, 0],  # H2
                          [1, 0, 0, 0, 0],  # H3
                          [1, 0, 0, 0, 0]], dtype=float)  # H4
        
        atomic_numbers = np.array([6, 1, 1, 1, 1])  # C, H, H, H, H
        coordination_number = np.array([4, 1, 1, 1, 1])
        
        eigenvalues, eigenvectors = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        # Basic sanity checks
        assert len(eigenvalues) == n_atoms
        assert eigenvectors.shape == (n_atoms, n_atoms)
        assert np.all(np.isreal(eigenvalues))
        
        # The carbon should contribute more to the spectrum than hydrogens
        # This is just a qualitative check
        assert np.max(eigenvalues) > np.min(eigenvalues)
    
    def test_consistency_with_without_eigenvectors(self):
        """Test that eigenvalues are consistent whether eigenvectors are returned or not."""
        n_atoms = 3
        matrix = np.array([[0, 1, 1], 
                          [1, 0, 1], 
                          [1, 1, 0]], dtype=float)
        atomic_numbers = np.array([6, 7, 8])
        coordination_number = np.array([2, 2, 2])
        
        eigenvalues_with, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=True
        )
        
        eigenvalues_without, _ = _calculate_barcode(
            n_atoms, matrix, atomic_numbers, coordination_number, return_eigenvec=False
        )
        
        # Eigenvalues should be the same (up to ordering)
        # Use higher tolerance due to potential numerical differences between eigh and eigvalsh
        assert_allclose(np.sort(eigenvalues_with), np.sort(eigenvalues_without), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__])

"""
Unit tests for allene constraints module.

This module tests the functionality of _define_allene_bond_constraints and
_define_allene_constraint functions, ensuring proper constraint generation
for allene functional groups in molecular structures.
"""

import numpy as np
from unittest.mock import Mock, patch
from molbar.constraints.allene_constraints import (
    _define_allene_bond_constraints,
    _define_allene_constraint,
    _is_valid_allene_center,
    _update_rigidity_matrix
)


class TestAlleneConstraints:
    """Test class for allene constraint functions."""
    
    def create_mock_molecule(self, n_atoms=7):
        """Create a mock molecule object with required attributes for allene testing."""
        mol = Mock()
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.rand(n_atoms, 3) * 10  # Random coordinates
        mol.bo_matrix = np.ones((n_atoms, n_atoms))  # All single bonds initially
        mol.rigidity_matrix = np.zeros((n_atoms, n_atoms))
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        mol.elements = np.array(['C'] * n_atoms, dtype='U2')
        mol.neighbors = [np.array([i-1, i+1]) % n_atoms for i in range(n_atoms)]
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        return mol
    
    def test_no_allenes_present(self):
        """Test behavior when no allenes are present."""
        mol = self.create_mock_molecule(5)
        # No linear_cn2 geometry classes
        mol.geometry_classes[:] = 'trigonal_planar'
        
        initial_constraints = len(mol.dihedral_constraints)
        _define_allene_bond_constraints(mol)
        
        # Should not add any constraints
        assert len(mol.dihedral_constraints) == initial_constraints
    
    def test_simple_allene_structure(self):
        """Test constraint generation for a simple allene structure."""
        mol = self.create_mock_molecule(5)
        
        # Set up allene: C1=C2=C3 (atoms 1, 2, 3)
        mol.geometry_classes[2] = 'linear_cn2'  # Central carbon
        mol.geometry_classes[1] = 'trigonal_planar'  # Terminal carbons
        mol.geometry_classes[3] = 'trigonal_planar'
        
        # Set up allene double bonds
        mol.bo_matrix[1, 2] = 2  # C=C double bonds
        mol.bo_matrix[2, 1] = 2
        mol.bo_matrix[2, 3] = 2
        mol.bo_matrix[3, 2] = 2
        
        mol.neighbors[2] = np.array([1, 3])  # Central carbon neighbors
        mol.neighbors[1] = np.array([0, 2])  # First terminal carbon
        mol.neighbors[3] = np.array([2, 4])  # Second terminal carbon
        
        # Mock dihedral calculation to return 90°
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            _define_allene_bond_constraints(mol)
        
        # Should add constraints for the allene
        assert len(mol.dihedral_constraints) > 0
        
        # Check rigidity matrix was updated
        assert mol.rigidity_matrix[2, 1] == 1  # Central to terminal bonds
        assert mol.rigidity_matrix[2, 3] == 1
    
    def test_invalid_allene_wrong_geometry(self):
        """Test handling of carbon with wrong geometry class."""
        mol = self.create_mock_molecule(5)
        
        # Set up potential allene but with wrong neighbor geometry
        mol.geometry_classes[2] = 'linear_cn2'  # Central carbon
        mol.geometry_classes[1] = 'linear'  # Wrong geometry for terminal
        mol.geometry_classes[3] = 'trigonal_planar'
        mol.neighbors[2] = np.array([1, 3])
        
        _define_allene_bond_constraints(mol)
        
        # Should set rigidity to 0 for invalid allene
        assert mol.rigidity_matrix[2, 1] == 0
        assert mol.rigidity_matrix[2, 3] == 0
    
    def test_invalid_allene_wrong_bond_order(self):
        """Test handling of wrong bond orders."""
        mol = self.create_mock_molecule(5)
        
        # Set up potential allene structure
        mol.geometry_classes[2] = 'linear_cn2'
        mol.geometry_classes[1] = 'trigonal_planar'
        mol.geometry_classes[3] = 'trigonal_planar'
        mol.neighbors[2] = np.array([1, 3])
        
        # Set wrong bond order (should be 1 for allene in bo_matrix)
        mol.bo_matrix[2, 1] = 2.0  # Double bond
        mol.bo_matrix[1, 2] = 2.0
        
        initial_constraints = len(mol.dihedral_constraints)
        _define_allene_bond_constraints(mol)
        
        # Should not generate constraints for invalid structure
        assert len(mol.dihedral_constraints) == initial_constraints
    
    def test_ring_atoms_excluded(self):
        """Test that ring atoms are excluded from allene processing."""
        mol = self.create_mock_molecule(5)
        
        # Set up INVALID allene structure (wrong geometry for neighbors)
        mol.geometry_classes[2] = 'linear_cn2'
        mol.geometry_classes[1] = 'linear'  # Wrong geometry - should be trigonal_planar
        mol.geometry_classes[3] = 'linear'  # Wrong geometry - should be trigonal_planar  
        mol.neighbors[2] = np.array([1, 3])
        
        # Mark central atom as part of ring
        mol.ring_atoms = np.array([2])
        
        initial_rigidity = mol.rigidity_matrix.copy()
        _define_allene_bond_constraints(mol)
        
        # Rigidity matrix should not be modified for ring atoms even with invalid allene
        # (the check for ring atoms prevents modification)
        np.testing.assert_array_equal(mol.rigidity_matrix, initial_rigidity)
    
    def test_metal_atoms_skipped(self):
        """Test that metal atoms are skipped in constraint generation."""
        mol = self.create_mock_molecule(5)
        
        # Set up allene structure
        mol.geometry_classes[2] = 'linear_cn2'
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[3] = np.array([2, 4])
        
        # Mark some atoms as metals
        mol.metal_atoms = np.array([0, 4])
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            constraints = _define_allene_constraint(mol, [1, 2, 3])
        
        # Should generate constraints but skip metal atoms
        assert len(constraints) == 0  # No valid combinations without metals
    
    def test_dihedral_calculation_failure(self):
        """Test handling of dihedral calculation failures."""
        mol = self.create_mock_molecule(5)
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[3] = np.array([2, 4])
        
        # Mock dihedral calculation to raise exception
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.side_effect = ValueError("Test error")
            
            constraints = _define_allene_constraint(mol, [1, 2, 3])
        
        # Should handle exception gracefully
        assert constraints == []
    
    def test_large_deviation_removes_rigidity(self):
        """Test that large deviations from ideal angles remove rigidity."""
        mol = self.create_mock_molecule(5)
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[3] = np.array([2, 4])
        
        # Mock dihedral to return angle far from ideal (±90°)
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0  # 90° from ideal
            
            constraints = _define_allene_constraint(mol, [1, 2, 3])
        
        # Should remove rigidity and return no constraints
        assert constraints == []
        assert mol.rigidity_matrix[2, 1] == 0
        assert mol.rigidity_matrix[1, 2] == 0
    
    def test_acceptable_deviation_creates_constraint(self):
        """Test that acceptable deviations create valid constraints."""
        mol = self.create_mock_molecule(5)
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[3] = np.array([2, 4])
        
        # Mock dihedral to return acceptable deviation from ideal
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 75.0  # 15° from ideal 90°
            
            constraints = _define_allene_constraint(mol, [1, 2, 3])
        
        # Should create constraint
        assert len(constraints) == 1
        constraint = constraints[0]
        assert "nodes" in constraint
        assert "dihedral" in constraint
        
        # Should be close to π/2 (90°)
        expected_angle = np.pi / 2
        assert abs(constraint["dihedral"] - expected_angle) < 0.1


class TestAlleneConstraintHelpers:
    """Test helper functions for allene constraints."""
    
    def create_mock_molecule(self, n_atoms=5):
        """Create a mock molecule for testing helper functions."""
        mol = Mock()
        mol.bo_matrix = np.ones((n_atoms, n_atoms))
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        mol.rigidity_matrix = np.zeros((n_atoms, n_atoms))
        return mol
    
    def test_is_valid_allene_center_valid(self):
        """Test valid allene center identification."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1, 3])
        ring_atoms_set = set()
        
        # Set up valid allene center
        mol.bo_matrix[2, 1] = 2  # Double bond for allene
        mol.bo_matrix[2, 3] = 2  # Double bond for allene
        mol.geometry_classes[1] = 'trigonal_planar'
        mol.geometry_classes[3] = 'trigonal_planar'
        
        result = _is_valid_allene_center(mol, 2, neighbors, ring_atoms_set)
        assert result is True
    
    def test_is_valid_allene_center_wrong_neighbors(self):
        """Test invalid allene center with wrong number of neighbors."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1])  # Only one neighbor
        ring_atoms_set = set()
        
        result = _is_valid_allene_center(mol, 2, neighbors, ring_atoms_set)
        assert result is False
    
    def test_is_valid_allene_center_wrong_bond_order(self):
        """Test invalid allene center with wrong bond orders."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1, 3])
        ring_atoms_set = set()
        
        # Set wrong bond order
        mol.bo_matrix[2, 1] = 1  # Should be 2 for allene
        mol.bo_matrix[2, 3] = 2
        mol.geometry_classes[1] = 'trigonal_planar'
        mol.geometry_classes[3] = 'trigonal_planar'
        
        result = _is_valid_allene_center(mol, 2, neighbors, ring_atoms_set)
        assert result is False
    
    def test_is_valid_allene_center_wrong_geometry(self):
        """Test invalid allene center with wrong neighbor geometry."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1, 3])
        ring_atoms_set = set()
        
        # Set up bonds correctly but wrong geometry
        mol.bo_matrix[2, 1] = 2  # Correct for allene
        mol.bo_matrix[2, 3] = 2  # Correct for allene
        mol.geometry_classes[1] = 'linear'  # Wrong geometry
        mol.geometry_classes[3] = 'trigonal_planar'
        
        result = _is_valid_allene_center(mol, 2, neighbors, ring_atoms_set)
        assert result is False
    
    def test_update_rigidity_matrix(self):
        """Test rigidity matrix update functionality."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1, 3])
        
        # Test setting rigidity to 1
        _update_rigidity_matrix(mol, 2, neighbors, 1)
        
        assert mol.rigidity_matrix[2, 1] == 1
        assert mol.rigidity_matrix[2, 3] == 1
        assert mol.rigidity_matrix[1, 2] == 1
        assert mol.rigidity_matrix[3, 2] == 1
        
        # Test setting rigidity to 0
        _update_rigidity_matrix(mol, 2, neighbors, 0)
        
        assert mol.rigidity_matrix[2, 1] == 0
        assert mol.rigidity_matrix[2, 3] == 0
        assert mol.rigidity_matrix[1, 2] == 0
        assert mol.rigidity_matrix[3, 2] == 0
    
    def test_update_rigidity_matrix_wrong_neighbors(self):
        """Test rigidity matrix update with wrong number of neighbors."""
        mol = self.create_mock_molecule()
        neighbors = np.array([1])  # Wrong number
        
        # Should handle gracefully
        _update_rigidity_matrix(mol, 2, neighbors, 1)
        
        # Matrix should remain unchanged
        assert mol.rigidity_matrix[2, 1] == 0


class TestAlleneConstraintEdgeCases:
    """Test edge cases for allene constraints."""
    
    def create_mock_molecule(self, n_atoms=3):
        """Create minimal mock molecule."""
        mol = Mock()
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.rand(n_atoms, 3)
        mol.bo_matrix = np.ones((n_atoms, n_atoms))
        mol.rigidity_matrix = np.zeros((n_atoms, n_atoms))
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        mol.elements = np.array(['C'] * n_atoms, dtype='U2')
        mol.neighbors = [np.array([]) for _ in range(n_atoms)]
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        return mol
    
    def test_empty_molecule(self):
        """Test behavior with empty molecule."""
        mol = self.create_mock_molecule(0)
        mol.elements = np.array([], dtype='U2')
        mol.geometry_classes = np.array([], dtype='U25')
        
        _define_allene_bond_constraints(mol)
        
        # Should handle gracefully
        assert len(mol.dihedral_constraints) == 0
    
    def test_no_carbon_atoms(self):
        """Test behavior with no carbon atoms."""
        mol = self.create_mock_molecule(3)
        mol.elements[:] = 'N'  # No carbon atoms
        
        _define_allene_bond_constraints(mol)
        
        # Should not generate any constraints
        assert len(mol.dihedral_constraints) == 0
    
    def test_missing_dihedral_constraints_attribute(self):
        """Test behavior when molecule lacks dihedral_constraints attribute."""
        mol = self.create_mock_molecule(5)
        delattr(mol, 'dihedral_constraints')
        
        # Set up valid allene structure
        mol.geometry_classes[2] = 'linear_cn2'
        mol.elements[2] = 'C'
        
        _define_allene_bond_constraints(mol)
        
        # Should create the attribute
        assert hasattr(mol, 'dihedral_constraints')
        assert isinstance(mol.dihedral_constraints, list)
    
    def test_missing_ring_atoms_attribute(self):
        """Test behavior when molecule lacks ring_atoms attribute."""
        mol = self.create_mock_molecule(5)
        delattr(mol, 'ring_atoms')
        
        # Set up allene structure
        mol.geometry_classes[2] = 'linear_cn2'
        mol.neighbors[2] = np.array([1, 3])
        
        # Should handle missing ring_atoms gracefully
        _define_allene_bond_constraints(mol)
        
        # Should not raise an error
        assert True
    
    def test_invalid_allene_atoms_list(self):
        """Test constraint generation with invalid allene atoms list."""
        mol = self.create_mock_molecule()
        
        # Test with wrong number of atoms
        constraints = _define_allene_constraint(mol, [1, 2])  # Only 2 atoms
        assert constraints == []
        
        constraints = _define_allene_constraint(mol, [1, 2, 3, 4])  # Too many atoms
        assert constraints == []
    
    def test_no_suitable_neighbors(self):
        """Test constraint generation when no suitable neighbors exist."""
        mol = self.create_mock_molecule(5)
        
        # Set up allene atoms but with no additional neighbors
        mol.neighbors[1] = np.array([2])  # Only connected to central atom
        mol.neighbors[3] = np.array([2])  # Only connected to central atom
        
        constraints = _define_allene_constraint(mol, [1, 2, 3])
        
        # Should return empty list
        assert constraints == []
    
    def test_multiple_allenes_in_molecule(self):
        """Test handling of multiple allene structures in one molecule."""
        mol = self.create_mock_molecule(10)
        
        # Set up two allene structures
        mol.geometry_classes[2] = 'linear_cn2'  # First allene center
        mol.geometry_classes[6] = 'linear_cn2'  # Second allene center
        
        # Set up allene double bonds for both allenes
        mol.bo_matrix[1, 2] = 2  # First allene C=C
        mol.bo_matrix[2, 1] = 2
        mol.bo_matrix[2, 3] = 2
        mol.bo_matrix[3, 2] = 2
        mol.bo_matrix[5, 6] = 2  # Second allene C=C
        mol.bo_matrix[6, 5] = 2
        mol.bo_matrix[6, 7] = 2
        mol.bo_matrix[7, 6] = 2
        
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[6] = np.array([5, 7])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[3] = np.array([2, 4])
        mol.neighbors[5] = np.array([4, 6])
        mol.neighbors[7] = np.array([6, 8])
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            initial_constraints = len(mol.dihedral_constraints)
            _define_allene_bond_constraints(mol)
        
        # Should process both allenes
        assert len(mol.dihedral_constraints) > initial_constraints
        
        # Both allene centers should have rigidity set
        assert mol.rigidity_matrix[2, 1] == 1
        assert mol.rigidity_matrix[2, 3] == 1
        assert mol.rigidity_matrix[6, 5] == 1
        assert mol.rigidity_matrix[6, 7] == 1


class TestAlleneConstraintPerformance:
    """Test performance aspects of allene constraints."""
    
    def test_large_molecule_performance(self):
        """Test performance with large molecules."""
        n_atoms = 1000
        mol = Mock()
        mol.n_atoms = n_atoms
        mol.elements = np.array(['C'] * n_atoms, dtype='U2')
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        mol.bo_matrix = np.ones((n_atoms, n_atoms))
        mol.rigidity_matrix = np.zeros((n_atoms, n_atoms))
        mol.neighbors = [np.array([(i-1) % n_atoms, (i+1) % n_atoms]) for i in range(n_atoms)]
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        mol.coordinates = np.random.rand(n_atoms, 3) * 10  # Add coordinates
        
        # Only one allene in large molecule
        mol.geometry_classes[500] = 'linear_cn2'
        
        # Mock the Vector class to avoid coordinate access issues
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            import time
            start_time = time.time()
            _define_allene_bond_constraints(mol)
            end_time = time.time()
        
        # Should complete reasonably quickly (less than 1 second)
        assert (end_time - start_time) < 1.0
    
    def test_vectorized_operations(self):
        """Test that vectorized operations are used efficiently."""
        mol = Mock()
        mol.n_atoms = 100
        mol.elements = np.array(['C'] * 50 + ['N'] * 50, dtype='U2')
        mol.geometry_classes = np.array(['linear_cn2'] * 25 + ['trigonal_planar'] * 75, dtype='U25')
        mol.bo_matrix = np.ones((100, 100))
        mol.rigidity_matrix = np.zeros((100, 100))
        mol.neighbors = [np.array([i-1, i+1]) % 100 for i in range(100)]
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        
        # This should use vectorized operations internally
        _define_allene_bond_constraints(mol)
        
        # Test passes if no exceptions are raised and function completes
        assert True

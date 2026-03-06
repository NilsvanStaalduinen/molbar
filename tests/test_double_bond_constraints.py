"""
Unit tests for double bond constraints module.

This module tests the functionality of _define_double_bond_constraints and
_define_double_bond_constraint functions, ensuring proper constraint generation
for double bonds in molecular structures.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from molbar.constraints.double_bond_constraints import (
    _define_double_bond_constraints,
    _define_double_bond_constraint
)


class TestDoubleBondConstraints:
    """Test class for double bond constraint functions."""
    
    def create_mock_molecule(self, n_atoms=5):
        """Create a mock molecule object with required attributes."""
        mol = Mock()
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.rand(n_atoms, 3) * 10  # Random coordinates
        mol.bo_matrix = np.zeros((n_atoms, n_atoms))
        mol.rigidity_matrix = np.ones((n_atoms, n_atoms))
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        mol.neighbors = [np.array([i+1, i+2]) % n_atoms for i in range(n_atoms)]
        mol.atomic_numbers = np.random.randint(1, 20, size=n_atoms)  # Random atomic numbers
        mol.metal_atoms = np.array([], dtype=int)
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        mol.ring_atoms = set()
        return mol
    
    def test_no_double_bonds(self):
        """Test behavior when no double bonds are present."""
        mol = self.create_mock_molecule()
        mol.bo_matrix = np.ones((5, 5))  # All bonds single
        
        initial_constraints = len(mol.dihedral_constraints)
        _define_double_bond_constraints(mol)
        
        # Should not add any constraints
        assert len(mol.dihedral_constraints) == initial_constraints
    
    def test_simple_double_bond(self):
        """Test constraint generation for a simple double bond."""
        mol = self.create_mock_molecule(4)
        # Create a double bond between atoms 1 and 2
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        
        # Set up neighbors: 0-1=2-3
        mol.neighbors[0] = np.array([1])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[3] = np.array([2])
        
        # Create a planar configuration
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],  # atom 0
            [1.0, 0.0, 0.0],  # atom 1
            [2.0, 0.0, 0.0],  # atom 2
            [3.0, 0.0, 0.0],  # atom 3
        ])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            _define_double_bond_constraints(mol)
            
            # Should add one dihedral constraint
            assert len(mol.dihedral_constraints) == 1
            constraint = mol.dihedral_constraints[0]
            assert 'nodes' in constraint
            assert 'dihedral' in constraint
            assert len(constraint['nodes']) == 4
    
    def test_inappropriate_geometry_classes(self):
        """Test that bonds with inappropriate geometry classes are handled correctly."""
        mol = self.create_mock_molecule(4)
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        
        # Set inappropriate geometry classes
        mol.geometry_classes[1] = 'octahedral'  # Not allowed
        mol.geometry_classes[2] = 'trigonal_planar'  # Allowed
        
        _define_double_bond_constraints(mol)
        
        # Should remove rigidity for this bond
        assert mol.rigidity_matrix[1, 2] == 0
        assert mol.rigidity_matrix[2, 1] == 0
        # Should not add constraints
        assert len(mol.dihedral_constraints) == 0
    
    def test_input_dihedral_constraint_skip(self):
        """Test that bonds already in input_dihedral are skipped."""
        mol = self.create_mock_molecule(4)
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        
        # Add the double bond atoms to input_dihedral
        mol.input_dihedral = [[0, 1, 2, 3]]
        
        _define_double_bond_constraints(mol)
        
        # Should not add any constraints
        assert len(mol.dihedral_constraints) == 0
    
    def test_metal_atoms_excluded(self):
        """Test that metal atoms are excluded from constraint generation."""
        mol = self.create_mock_molecule(4)
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        
        # Set neighbors
        mol.neighbors[0] = np.array([1])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[2] = np.array([1, 3])
        mol.neighbors[3] = np.array([2])
        
        # Make atom 0 a metal
        mol.metal_atoms = np.array([0])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 0.0
            
            _define_double_bond_constraints(mol)
            
            # Should not create constraints involving metal atoms
            assert len(mol.dihedral_constraints) == 0
    
    def test_multiple_double_bonds(self):
        """Test handling of multiple double bonds."""
        mol = self.create_mock_molecule(6)
        
        # Create two double bonds: 0=1 and 3=4
        mol.bo_matrix[0, 1] = 2.0
        mol.bo_matrix[1, 0] = 2.0
        mol.bo_matrix[3, 4] = 2.0
        mol.bo_matrix[4, 3] = 2.0
        
        # Set up neighbors for multiple double bonds
        mol.neighbors[0] = np.array([1, 5])
        mol.neighbors[1] = np.array([0, 2])
        mol.neighbors[2] = np.array([1])
        mol.neighbors[3] = np.array([4, 5])
        mol.neighbors[4] = np.array([3, 2])
        mol.neighbors[5] = np.array([0, 3])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 0.0
            
            _define_double_bond_constraints(mol)
            
            # Should create constraints for both double bonds
            assert len(mol.dihedral_constraints) >= 2
    
    def test_allowed_geometry_classes(self):
        """Test that all allowed geometry classes are accepted."""
        allowed_classes = ["trigonal_planar", "bent", "t_shaped"]
        
        for geometry_class in allowed_classes:
            mol = self.create_mock_molecule(4)
            mol.bo_matrix[1, 2] = 2.0
            mol.bo_matrix[2, 1] = 2.0
            mol.geometry_classes[1] = geometry_class
            mol.geometry_classes[2] = geometry_class
            
            mol.neighbors[0] = np.array([1])
            mol.neighbors[1] = np.array([0, 2])
            mol.neighbors[2] = np.array([1, 3])
            mol.neighbors[3] = np.array([2])
            
            with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
                mock_vector.return_value.calculate_dihedral.return_value = 0.0
                
                initial_rigidity = mol.rigidity_matrix[1, 2]
                _define_double_bond_constraints(mol)
                
                # Should not modify rigidity for allowed geometry classes
                assert mol.rigidity_matrix[1, 2] == initial_rigidity


class TestDefineSingleDoubleBondConstraint:
    """Test class for _define_double_bond_constraint function."""
    
    def create_mock_molecule(self, coordinates, neighbors, metal_atoms=None):
        """Create a mock molecule with specific coordinates and neighbors."""
        mol = Mock()
        mol.coordinates = np.array(coordinates)
        mol.neighbors = neighbors
        mol.metal_atoms = np.array(metal_atoms if metal_atoms else [], dtype=int)
        return mol
    
    def test_planar_configuration(self):
        """Test constraint generation for planar double bond configuration."""
        # Create a planar ethene-like molecule: H2C=CH2
        coordinates = [
            [-1.0, 0.0, 0.0],  # H
            [0.0, 0.0, 0.0],   # C
            [1.0, 0.0, 0.0],   # C  
            [2.0, 0.0, 0.0],   # H
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([1, 2])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            constraints = _define_double_bond_constraint(mol, double_bond)
            
            assert len(constraints) == 1
            constraint = constraints[0]
            assert np.array_equal(constraint['nodes'], [0, 1, 2, 3])
            assert np.isclose(constraint['dihedral'], np.pi)  # 180 degrees in radians
    
    def test_non_planar_configuration(self):
        """Test constraint generation for non-planar configuration."""
        # Create a twisted configuration
        coordinates = [
            [-1.0, 0.0, 0.0],  # H
            [0.0, 0.0, 0.0],   # C
            [1.0, 0.0, 0.0],   # C
            [2.0, 1.0, 0.0],   # H (twisted 90 degrees)
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([1, 2])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            # Simulate a 90-degree dihedral
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            constraints = _define_double_bond_constraint(mol, double_bond)
            
            assert len(constraints) == 1
            constraint = constraints[0]
            # Should choose 0° as closest to 90° (both 0° and 180° are equidistant, algorithm picks first: 0°)
            assert np.isclose(constraint['dihedral'], 0.0)
    
    def test_zero_degree_preference(self):
        """Test that 0° is chosen when it's the closest ideal angle."""
        coordinates = [
            [-1.0, 0.0, 0.0],  # H
            [0.0, 0.0, 0.0],   # C
            [1.0, 0.0, 0.0],   # C
            [2.0, 0.0, 0.0],   # H
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([1, 2])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 10.0  # Close to 0°
            
            constraints = _define_double_bond_constraint(mol, double_bond)
            
            assert len(constraints) == 1
            constraint = constraints[0]
            assert np.isclose(constraint['dihedral'], 0.0)
    
    def test_metal_atoms_excluded_in_constraint(self):
        """Test that metal atoms are excluded from individual constraints."""
        coordinates = [
            [-1.0, 0.0, 0.0],  # Metal
            [0.0, 0.0, 0.0],   # C
            [1.0, 0.0, 0.0],   # C
            [2.0, 0.0, 0.0],   # H
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors, metal_atoms=[0])
        double_bond = np.array([1, 2])
        
        constraints = _define_double_bond_constraint(mol, double_bond)
        
        # Should not create constraints involving metal atom 0
        assert len(constraints) == 0
    
    def test_multiple_neighbors(self):
        """Test constraint generation with multiple neighbors on each side."""
        # Create a molecule with multiple neighbors: H2C=CH2 with extra hydrogens
        coordinates = [
            [-1.0, 1.0, 0.0],  # H1 on first carbon
            [-1.0, -1.0, 0.0], # H2 on first carbon
            [0.0, 0.0, 0.0],   # C1
            [1.0, 0.0, 0.0],   # C2
            [2.0, 1.0, 0.0],   # H1 on second carbon
            [2.0, -1.0, 0.0],  # H2 on second carbon
        ]
        neighbors = [
            np.array([2]),     # H1 -> C1
            np.array([2]),     # H2 -> C1
            np.array([0, 1, 3]), # C1 -> H1, H2, C2
            np.array([2, 4, 5]), # C2 -> C1, H1, H2
            np.array([3]),     # H1 -> C2
            np.array([3]),     # H2 -> C2
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([2, 3])  # C1=C2
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 0.0
            
            constraints = _define_double_bond_constraint(mol, double_bond)
            
            # Should create 4 constraints (2 neighbors × 2 neighbors)
            assert len(constraints) == 4
            
            # Verify all constraints have correct structure
            for constraint in constraints:
                assert 'nodes' in constraint
                assert 'dihedral' in constraint
                assert len(constraint['nodes']) == 4
                assert constraint['nodes'][1] == 2  # First carbon
                assert constraint['nodes'][2] == 3  # Second carbon
    
    def test_no_neighbors(self):
        """Test behavior when atoms have no suitable neighbors."""
        coordinates = [
            [0.0, 0.0, 0.0],   # C1
            [1.0, 0.0, 0.0],   # C2
        ]
        neighbors = [
            np.array([1]),  # C1 only connected to C2
            np.array([0]),  # C2 only connected to C1
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([0, 1])
        
        constraints = _define_double_bond_constraint(mol, double_bond)
        
        # Should not create constraints without additional neighbors
        assert len(constraints) == 0
    
    def test_vector_calculation_error_handling(self):
        """Test error handling when Vector calculation fails."""
        coordinates = [
            [-1.0, 0.0, 0.0],  # H
            [0.0, 0.0, 0.0],   # C
            [1.0, 0.0, 0.0],   # C
            [2.0, 0.0, 0.0],   # H
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([1, 2])
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.side_effect = ValueError("Invalid coordinates")
            
            constraints = _define_double_bond_constraint(mol, double_bond)
            
            # Should handle error gracefully and return empty list
            assert len(constraints) == 0
    
    def test_ideal_angle_selection(self):
        """Test that the correct ideal angle is selected based on current dihedral."""
        test_cases = [
            (-170.0, -np.pi),      # Close to -180°
            (-10.0, 0.0),          # Close to 0°
            (10.0, 0.0),           # Close to 0°
            (90.0, 0.0),           # Equidistant to 0° and 180°, algorithm picks 0°
            (170.0, np.pi),        # Close to 180°
            (-90.0, -np.pi),       # Closer to -180°
        ]
        
        coordinates = [
            [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]
        ]
        neighbors = [
            np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])
        ]
        
        mol = self.create_mock_molecule(coordinates, neighbors)
        double_bond = np.array([1, 2])
        
        for current_angle, expected_ideal in test_cases:
            with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
                mock_vector.return_value.calculate_dihedral.return_value = current_angle
                
                constraints = _define_double_bond_constraint(mol, double_bond)
                
                assert len(constraints) == 1
                assert np.isclose(constraints[0]['dihedral'], expected_ideal, atol=1e-10)


class TestIntegration:
    """Integration tests for the double bond constraints system."""
    
    def test_ethene_molecule(self):
        """Test constraint generation for ethene (H2C=CH2)."""
        mol = Mock()
        mol.n_atoms = 6
        
        # Ethene coordinates (planar)
        mol.coordinates = np.array([
            [-1.2, 0.6, 0.0],   # H
            [-1.2, -0.6, 0.0],  # H
            [0.0, 0.0, 0.0],    # C
            [1.33, 0.0, 0.0],   # C
            [2.53, 0.6, 0.0],   # H
            [2.53, -0.6, 0.0],  # H
        ])
        
        # Bond order matrix with C=C double bond
        mol.bo_matrix = np.zeros((6, 6))
        mol.bo_matrix[2, 3] = 2.0  # C=C double bond
        mol.bo_matrix[3, 2] = 2.0
        
        # Set up other attributes
        mol.rigidity_matrix = np.ones((6, 6))
        mol.geometry_classes = np.array(['linear', 'linear', 'trigonal_planar', 
                                       'trigonal_planar', 'linear', 'linear'], dtype='U25')
        mol.neighbors = [
            np.array([2]),      # H -> C
            np.array([2]),      # H -> C  
            np.array([0, 1, 3]), # C -> H, H, C
            np.array([2, 4, 5]), # C -> C, H, H
            np.array([3]),      # H -> C
            np.array([3]),      # H -> C
        ]
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            _define_double_bond_constraints(mol)
            
            # Should create multiple dihedral constraints for the double bond
            assert len(mol.dihedral_constraints) == 4  # 2 H on each C × 2 H on other C
            
            # All constraints should have 4 atoms and a dihedral angle
            for constraint in mol.dihedral_constraints:
                assert len(constraint['nodes']) == 4
                assert 'dihedral' in constraint
                assert constraint['nodes'][1] == 2  # First carbon
                assert constraint['nodes'][2] == 3  # Second carbon


if __name__ == '__main__':
    pytest.main([__file__])
    #TestDoubleBondConstraints().test_inappropriate_geometry_classes()

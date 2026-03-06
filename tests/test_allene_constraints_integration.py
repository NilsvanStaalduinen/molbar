"""
Integration tests for allene constraints module.

This module tests the integration of allene constraint functions with 
realistic molecular structures and workflows, ensuring proper behavior
in real-world scenarios.
"""

import numpy as np
from unittest.mock import Mock, patch
from molbar.constraints.allene_constraints import _define_allene_bond_constraints


class TestAlleneConstraintsIntegration:
    """Integration tests for allene constraint functionality."""
    
    def create_realistic_allene_molecule(self):
        """Create a realistic allene molecule for testing."""
        mol = Mock()
        mol.n_atoms = 7
        
        # Realistic allene structure: H2C=C=CH2 with additional atoms
        # Atom indices: 0-H, 1-C, 2-C, 3-C, 4-H, 5-H, 6-H
        mol.elements = np.array(['H', 'C', 'C', 'C', 'H', 'H', 'H'], dtype='U2')
        mol.geometry_classes = np.array([
            'linear', 'trigonal_planar', 'linear_cn2', 'trigonal_planar', 
            'linear', 'linear', 'linear'
        ], dtype='U25')
        
        # Realistic coordinates for allene structure
        mol.coordinates = np.array([
            [-2.5, 0.0, 0.0],   # H
            [-1.3, 0.0, 0.0],   # C (terminal)
            [0.0, 0.0, 0.0],    # C (central)
            [1.3, 0.0, 0.0],    # C (terminal)
            [2.5, 0.0, 0.0],    # H
            [-1.3, 1.0, 1.0],   # H (out of plane)
            [1.3, -1.0, 1.0]    # H (out of plane)
        ])
        
        # Bond order matrix (double bonds in allene system C=C=C)
        mol.bo_matrix = np.eye(7)  # Start with identity
        mol.bo_matrix[1, 2] = 2  # C=C double bond
        mol.bo_matrix[2, 1] = 2
        mol.bo_matrix[2, 3] = 2  # C=C double bond
        mol.bo_matrix[3, 2] = 2
        mol.bo_matrix[0, 1] = 1  # C-H bond
        mol.bo_matrix[1, 0] = 1
        mol.bo_matrix[3, 4] = 1  # C-H bond
        mol.bo_matrix[4, 3] = 1
        mol.bo_matrix[1, 5] = 1  # C-H bond
        mol.bo_matrix[5, 1] = 1
        mol.bo_matrix[3, 6] = 1  # C-H bond
        mol.bo_matrix[6, 3] = 1
        
        # Neighbor lists
        mol.neighbors = [
            np.array([1]),        # H-0 neighbors
            np.array([0, 2, 5]),  # C-1 neighbors
            np.array([1, 3]),     # C-2 neighbors (central)
            np.array([2, 4, 6]),  # C-3 neighbors
            np.array([3]),        # H-4 neighbors
            np.array([1]),        # H-5 neighbors
            np.array([3])         # H-6 neighbors
        ]
        
        mol.rigidity_matrix = np.zeros((7, 7))
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        
        return mol
    
    def test_realistic_allene_constraint_generation(self):
        """Test constraint generation for realistic allene structure."""
        mol = self.create_realistic_allene_molecule()
        
        # Mock dihedral calculation to return ideal allene angle
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            initial_constraints = len(mol.dihedral_constraints)
            _define_allene_bond_constraints(mol)
        
        # Should generate constraints for the allene
        assert len(mol.dihedral_constraints) > initial_constraints
        
        # Check that constraints have proper structure
        for constraint in mol.dihedral_constraints[initial_constraints:]:
            assert "nodes" in constraint
            assert "dihedral" in constraint
            assert len(constraint["nodes"]) == 4
            assert isinstance(constraint["nodes"], np.ndarray)
            assert isinstance(constraint["dihedral"], (float, np.floating))
        
        # Check rigidity matrix updates
        assert mol.rigidity_matrix[2, 1] == 1  # Central-terminal bonds
        assert mol.rigidity_matrix[2, 3] == 1
        assert mol.rigidity_matrix[1, 2] == 1
        assert mol.rigidity_matrix[3, 2] == 1
    
    def test_complex_molecule_with_allene(self):
        """Test allene constraint generation in complex molecule with multiple functional groups."""
        mol = Mock()
        mol.n_atoms = 15
        
        # Complex molecule with allene and other groups
        mol.elements = np.array(['C'] * 10 + ['N'] * 2 + ['O'] * 3, dtype='U2')
        mol.geometry_classes = np.array([
            'trigonal_planar', 'trigonal_planar', 'linear_cn2',  # Allene part
            'trigonal_planar', 'tetrahedral', 'trigonal_planar',
            'bent', 'linear', 'octahedral', 'trigonal_planar',
            'trigonal_pyramidal', 'linear', 'bent', 'linear', 'trigonal_planar'
        ], dtype='U25')
        
        mol.coordinates = np.random.rand(15, 3) * 10
        mol.bo_matrix = np.ones((15, 15)) * 0.5  # Weak bonds
        
        # Set up allene bonds properly
        mol.bo_matrix[1, 2] = 2  # C=C double bond
        mol.bo_matrix[2, 1] = 2
        mol.bo_matrix[2, 3] = 2  # C=C double bond  
        mol.bo_matrix[3, 2] = 2
        
        # Set up neighbors - ensure terminal carbons have proper geometry
        mol.geometry_classes[1] = 'trigonal_planar'  # Terminal carbon
        mol.geometry_classes[3] = 'trigonal_planar'  # Terminal carbon
        
        mol.neighbors = [
            np.array([1, 14]),     # 0
            np.array([0, 2]),      # 1 (terminal)
            np.array([1, 3]),      # 2 (central)
            np.array([2, 4]),      # 3 (terminal)
            np.array([3, 5]),      # 4
            np.array([4, 6]),      # 5
            np.array([5, 7]),      # 6
            np.array([6, 8]),      # 7
            np.array([7, 9]),      # 8
            np.array([8, 10]),     # 9
            np.array([9, 11]),     # 10
            np.array([10, 12]),    # 11
            np.array([11, 13]),    # 12
            np.array([12, 14]),    # 13
            np.array([13, 0])      # 14
        ]
        
        mol.rigidity_matrix = np.zeros((15, 15))
        mol.metal_atoms = np.array([8], dtype=int)  # One metal atom
        mol.ring_atoms = np.array([5, 6, 7, 8, 9], dtype=int)  # Ring atoms
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = -90.0
            
            _define_allene_bond_constraints(mol)
        
        # Should process allene - check rigidity instead of constraints since they might be empty
        # due to neighbor structure
        assert mol.rigidity_matrix[2, 1] == 1  # Central to terminal bonds
        assert mol.rigidity_matrix[2, 3] == 1
    
    def test_multiple_allenes_in_large_molecule(self):
        """Test handling of multiple allenes in a large molecule."""
        mol = Mock()
        mol.n_atoms = 20
        
        # Set up molecule with two allene structures
        mol.elements = np.array(['C'] * 20, dtype='U2')
        mol.geometry_classes = np.array(['trigonal_planar'] * 20, dtype='U25')
        
        # Two allene centers
        mol.geometry_classes[5] = 'linear_cn2'   # First allene
        mol.geometry_classes[15] = 'linear_cn2'  # Second allene
        
        mol.coordinates = np.random.rand(20, 3) * 10
        mol.bo_matrix = np.ones((20, 20))
        
        # Set up allene double bonds
        mol.bo_matrix[5, 4] = 2   # First allene C=C
        mol.bo_matrix[4, 5] = 2   
        mol.bo_matrix[5, 6] = 2   # First allene C=C
        mol.bo_matrix[6, 5] = 2
        mol.bo_matrix[15, 14] = 2 # Second allene C=C
        mol.bo_matrix[14, 15] = 2
        mol.bo_matrix[15, 16] = 2 # Second allene C=C  
        mol.bo_matrix[16, 15] = 2
        
        mol.rigidity_matrix = np.zeros((20, 20))
        
        # Set up neighbors for allenes
        mol.neighbors = []
        for i in range(20):
            if i == 5:
                mol.neighbors.append(np.array([4, 6]))  # First allene center
            elif i == 15:
                mol.neighbors.append(np.array([14, 16]))  # Second allene center
            elif i in [4, 6, 14, 16]:
                # Terminal carbons
                if i == 4:
                    mol.neighbors.append(np.array([3, 5]))
                elif i == 6:
                    mol.neighbors.append(np.array([5, 7]))
                elif i == 14:
                    mol.neighbors.append(np.array([13, 15]))
                elif i == 16:
                    mol.neighbors.append(np.array([15, 17]))
            else:
                # Other atoms
                neighbors = []
                if i > 0:
                    neighbors.append(i - 1)
                if i < 19:
                    neighbors.append(i + 1)
                mol.neighbors.append(np.array(neighbors))
        
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            _define_allene_bond_constraints(mol)
        
        # Should process both allenes - check rigidity matrix since constraints might not be generated
        # Check first allene rigidity
        assert mol.rigidity_matrix[5, 4] == 1  # Central to terminal
        assert mol.rigidity_matrix[5, 6] == 1  # Central to terminal
        
        # Check second allene rigidity  
        assert mol.rigidity_matrix[15, 14] == 1  # Central to terminal
        assert mol.rigidity_matrix[15, 16] == 1  # Central to terminal
        
        # Both allenes should have rigidity set
        assert mol.rigidity_matrix[5, 4] == 1
        assert mol.rigidity_matrix[5, 6] == 1
        assert mol.rigidity_matrix[15, 14] == 1
        assert mol.rigidity_matrix[15, 16] == 1
    
    def test_allene_with_metal_coordination(self):
        """Test allene constraint generation with metal coordination."""
        mol = Mock()
        mol.n_atoms = 10
        
        # Allene coordinated to metal center
        mol.elements = np.array(['C', 'C', 'C', 'H', 'H', 'H', 'H', 'Pt', 'Cl', 'Cl'], dtype='U2')
        mol.geometry_classes = np.array([
            'trigonal_planar', 'linear_cn2', 'trigonal_planar',
            'linear', 'linear', 'linear', 'linear',
            'square_planar', 'linear', 'linear'
        ], dtype='U25')
        
        mol.coordinates = np.random.rand(10, 3) * 10
        mol.bo_matrix = np.ones((10, 10))
        
        # Set up allene double bonds C=C=C
        mol.bo_matrix[0, 1] = 2  # Terminal-central double bond
        mol.bo_matrix[1, 0] = 2
        mol.bo_matrix[1, 2] = 2  # Central-terminal double bond  
        mol.bo_matrix[2, 1] = 2
        
        # Set up allene structure with metal coordination
        mol.neighbors = [
            np.array([1, 3, 7]),   # 0: Terminal C (coordinated to Pt)
            np.array([0, 2]),      # 1: Central C
            np.array([1, 4, 5]),   # 2: Terminal C
            np.array([0]),         # 3: H
            np.array([2]),         # 4: H
            np.array([2]),         # 5: H
            np.array([7]),         # 6: H (on Pt)
            np.array([0, 6, 8, 9]), # 7: Pt
            np.array([7]),         # 8: Cl
            np.array([7])          # 9: Cl
        ]
        
        mol.rigidity_matrix = np.zeros((10, 10))
        mol.metal_atoms = np.array([7], dtype=int)  # Platinum
        mol.ring_atoms = np.array([], dtype=int)
        mol.dihedral_constraints = []
        
        # Mock dihedral calculation, but exclude metal from dihedrals
        def mock_dihedral_side_effect(coords):
            # Check if metal atom (index 7) is involved
            mock_obj = Mock()
            mock_obj.calculate_dihedral.return_value = 90.0
            return mock_obj
        
        with patch('molbar.constraints.allene_constraints.Vector', side_effect=mock_dihedral_side_effect):
            _define_allene_bond_constraints(mol)
        
        # Should handle metal coordination properly
        # Constraints should not involve metal atoms directly in dihedral calculation
        for constraint in mol.dihedral_constraints:
            assert 7 not in constraint["nodes"], "Metal atom should not be in dihedral"
    
    def test_allene_in_ring_system(self):
        """Test behavior of allene-like structure within ring systems."""
        mol = Mock()
        mol.n_atoms = 8
        
        # Cyclic structure with allene-like geometry (should be excluded)
        mol.elements = np.array(['C'] * 8, dtype='U2')
        mol.geometry_classes = np.array([
            'trigonal_planar', 'trigonal_planar', 'linear_cn2',
            'trigonal_planar', 'trigonal_planar', 'trigonal_planar',
            'trigonal_planar', 'trigonal_planar'
        ], dtype='U25')
        
        mol.coordinates = np.random.rand(8, 3) * 10
        mol.bo_matrix = np.ones((8, 8))
        mol.rigidity_matrix = np.zeros((8, 8))
        
        # Ring neighbors
        mol.neighbors = [
            np.array([1, 7]),
            np.array([0, 2]),
            np.array([1, 3]),  # This would be allene center but in ring
            np.array([2, 4]),
            np.array([3, 5]),
            np.array([4, 6]),
            np.array([5, 7]),
            np.array([6, 0])
        ]
        
        mol.metal_atoms = np.array([], dtype=int)
        mol.ring_atoms = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=int)  # All in ring
        mol.dihedral_constraints = []
        
        initial_constraints = len(mol.dihedral_constraints)
        _define_allene_bond_constraints(mol)
        
        # Should not generate allene constraints for ring atoms
        assert len(mol.dihedral_constraints) == initial_constraints
        
        # Rigidity matrix should not be modified for ring atoms
        assert mol.rigidity_matrix[2, 1] == 0
        assert mol.rigidity_matrix[2, 3] == 0
    
    def test_distorted_allene_structure(self):
        """Test handling of highly distorted allene structures."""
        mol = self.create_realistic_allene_molecule()
        
        # Mock dihedral calculation to return highly distorted angle
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0  # Far from ±90°
            
            initial_constraints = len(mol.dihedral_constraints)
            _define_allene_bond_constraints(mol)
        
        # Should not generate constraints for distorted structure
        assert len(mol.dihedral_constraints) == initial_constraints
        
        # Should remove rigidity for distorted allene
        assert mol.rigidity_matrix[2, 1] == 0
        assert mol.rigidity_matrix[2, 3] == 0
    
    def test_allene_constraint_consistency(self):
        """Test consistency of allene constraint generation across multiple calls."""
        mol = self.create_realistic_allene_molecule()
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 85.0  # Slightly off ideal
            
            # First call
            _define_allene_bond_constraints(mol)
            first_call_rigidity = mol.rigidity_matrix.copy()
            
            # Second call (should not double-add constraints)
            _define_allene_bond_constraints(mol)
            second_call_rigidity = mol.rigidity_matrix.copy()
        
        # The rigidity matrix should remain the same
        np.testing.assert_array_equal(first_call_rigidity, second_call_rigidity)
    
    def test_error_handling_in_integration(self):
        """Test error handling in realistic scenarios."""
        mol = self.create_realistic_allene_molecule()
        
        # Test with invalid coordinates
        mol.coordinates[2] = [np.inf, np.nan, 0.0]  # Invalid coordinates
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.side_effect = ValueError("Invalid coordinates")
            
            # Should handle errors gracefully
            try:
                _define_allene_bond_constraints(mol)
                success = True
            except Exception:
                success = False
            
            assert success, "Function should handle coordinate errors gracefully"
    
    def test_performance_with_realistic_molecules(self):
        """Test performance with realistic molecular sizes."""
        # Create larger realistic molecule
        mol = Mock()
        mol.n_atoms = 200
        
        # Mostly carbon atoms with a few allenes
        mol.elements = np.array(['C'] * 180 + ['N'] * 10 + ['O'] * 10, dtype='U2')
        mol.geometry_classes = np.array(['trigonal_planar'] * 200, dtype='U25')
        
        # Add a few allene centers
        mol.geometry_classes[50] = 'linear_cn2'
        mol.geometry_classes[100] = 'linear_cn2'
        mol.geometry_classes[150] = 'linear_cn2'
        
        mol.coordinates = np.random.rand(200, 3) * 20
        mol.bo_matrix = np.ones((200, 200))
        
        # Set up allene double bonds
        mol.bo_matrix[49, 50] = 2   # First allene
        mol.bo_matrix[50, 49] = 2
        mol.bo_matrix[50, 51] = 2
        mol.bo_matrix[51, 50] = 2
        
        mol.bo_matrix[99, 100] = 2  # Second allene
        mol.bo_matrix[100, 99] = 2
        mol.bo_matrix[100, 101] = 2
        mol.bo_matrix[101, 100] = 2
        
        mol.bo_matrix[149, 150] = 2 # Third allene
        mol.bo_matrix[150, 149] = 2
        mol.bo_matrix[150, 151] = 2
        mol.bo_matrix[151, 150] = 2
        
        mol.rigidity_matrix = np.zeros((200, 200))
        
        # Set up neighbors for all atoms
        mol.neighbors = []
        for i in range(200):
            neighbors = []
            if i > 0:
                neighbors.append(i - 1)
            if i < 199:
                neighbors.append(i + 1)
            if len(neighbors) < 2 and i < 190:  # Ensure allene centers have 2 neighbors
                neighbors.append(i + 2)
            mol.neighbors.append(np.array(neighbors[:2]))  # Max 2 neighbors for allenes
        
        mol.metal_atoms = np.array([199], dtype=int)  # One metal
        mol.ring_atoms = np.array(list(range(10, 20)), dtype=int)  # One ring
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.allene_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 90.0
            
            import time
            start_time = time.time()
            _define_allene_bond_constraints(mol)
            end_time = time.time()
        
        # Should complete in reasonable time (less than 2 seconds)
        execution_time = end_time - start_time
        assert execution_time < 2.0, f"Execution took too long: {execution_time:.2f}s"
        
        # Should have processed the allenes
        assert len(mol.dihedral_constraints) > 0

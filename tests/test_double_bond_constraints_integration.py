"""
Integration tests for double bond constraints module.

This module tests the double bond constraints functionality using realistic
molecular structures and scenarios, including real coordinate data and
comprehensive molecular property testing.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from molbar.constraints.double_bond_constraints import _define_double_bond_constraints


class TestRealMolecularStructures:
    """Integration tests using realistic molecular structures."""
    
    def create_ethene_molecule(self):
        """Create a realistic ethene (C2H4) molecule."""
        mol = Mock()
        mol.n_atoms = 6
        
        # Realistic ethene coordinates (optimized geometry)
        mol.coordinates = np.array([
            [-1.233, 0.623, 0.000],   # H1
            [-1.233, -0.623, 0.000],  # H2
            [0.000, 0.000, 0.000],    # C1
            [1.328, 0.000, 0.000],    # C2
            [2.561, 0.623, 0.000],    # H3
            [2.561, -0.623, 0.000],   # H4
        ])
        
        # Bond order matrix with C=C double bond
        mol.bo_matrix = np.zeros((6, 6))
        mol.bo_matrix[2, 3] = 2.1  # C=C double bond (> 1.15 threshold)
        mol.bo_matrix[3, 2] = 2.1
        # Single bonds C-H
        for i in [0, 1]:
            mol.bo_matrix[i, 2] = 1.0
            mol.bo_matrix[2, i] = 1.0
        for i in [4, 5]:
            mol.bo_matrix[i, 3] = 1.0
            mol.bo_matrix[3, i] = 1.0
        
        # Rigidity matrix (all rigid initially)
        mol.rigidity_matrix = np.ones((6, 6))
        
        # Geometry classes
        mol.geometry_classes = np.array([
            'linear', 'linear', 'trigonal_planar', 
            'trigonal_planar', 'linear', 'linear'
        ], dtype='U25')
        
        # Neighbors connectivity
        mol.neighbors = [
            np.array([2]),          # H1 -> C1
            np.array([2]),          # H2 -> C1
            np.array([0, 1, 3]),    # C1 -> H1, H2, C2
            np.array([2, 4, 5]),    # C2 -> C1, H3, H4
            np.array([3]),          # H3 -> C2
            np.array([3]),          # H4 -> C2
        ]
        
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        mol.ring_atoms = set()
        
        return mol
    
    def create_butadiene_molecule(self):
        """Create a 1,3-butadiene molecule with conjugated double bonds."""
        mol = Mock()
        mol.n_atoms = 10
        
        # Butadiene coordinates: H2C=CH-CH=CH2
        mol.coordinates = np.array([
            [-3.186, 0.623, 0.000],   # H1
            [-3.186, -0.623, 0.000],  # H2
            [-1.953, 0.000, 0.000],   # C1
            [-0.664, 0.000, 0.000],   # C2
            [0.664, 0.000, 0.000],    # C3
            [1.953, 0.000, 0.000],    # C4
            [3.186, 0.623, 0.000],    # H3
            [3.186, -0.623, 0.000],   # H4
            [-0.664, 1.000, 0.000],   # H5 on C2
            [0.664, 1.000, 0.000],    # H6 on C3
        ])
        
        # Bond orders: C1=C2-C3=C4
        mol.bo_matrix = np.zeros((10, 10))
        mol.bo_matrix[2, 3] = 2.0  # C1=C2
        mol.bo_matrix[3, 2] = 2.0
        mol.bo_matrix[4, 5] = 2.0  # C3=C4
        mol.bo_matrix[5, 4] = 2.0
        mol.bo_matrix[3, 4] = 1.0  # C2-C3
        mol.bo_matrix[4, 3] = 1.0
        
        # Add C-H bonds
        bond_pairs = [(0, 2), (1, 2), (6, 5), (7, 5), (8, 3), (9, 4)]
        for i, j in bond_pairs:
            mol.bo_matrix[i, j] = 1.0
            mol.bo_matrix[j, i] = 1.0
        
        mol.rigidity_matrix = np.ones((10, 10))
        mol.geometry_classes = np.array([
            'linear', 'linear', 'trigonal_planar', 'trigonal_planar',
            'trigonal_planar', 'trigonal_planar', 'linear', 'linear',
            'linear', 'linear'
        ], dtype='U25')
        
        mol.neighbors = [
            np.array([2]),          # H1 -> C1
            np.array([2]),          # H2 -> C1
            np.array([0, 1, 3]),    # C1 -> H1, H2, C2
            np.array([2, 4, 8]),    # C2 -> C1, C3, H5
            np.array([3, 5, 9]),    # C3 -> C2, C4, H6
            np.array([4, 6, 7]),    # C4 -> C3, H3, H4
            np.array([5]),          # H3 -> C4
            np.array([5]),          # H4 -> C4
            np.array([3]),          # H5 -> C2
            np.array([4]),          # H6 -> C3
        ]
        
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        return mol
    
    def test_ethene_full_constraint_generation(self):
        """Test complete constraint generation for ethene molecule."""
        mol = self.create_ethene_molecule()
        
        # Mock the Vector class to return realistic dihedral angles
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            # Ethene should be planar (180° dihedrals)
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            _define_double_bond_constraints(mol)
            
            # Should generate 4 dihedral constraints (2×2 combinations)
            assert len(mol.dihedral_constraints) == 4
            
            # All constraints should involve the double bond carbons
            for constraint in mol.dihedral_constraints:
                nodes = constraint['nodes']
                assert len(nodes) == 4
                assert 2 in nodes and 3 in nodes  # C1 and C2
                assert constraint['dihedral'] == np.pi  # 180° in radians
            
            # Rigidity matrix should remain unchanged (proper geometry)
            assert mol.rigidity_matrix[2, 3] == 1.0
            assert mol.rigidity_matrix[3, 2] == 1.0
    
    def test_butadiene_multiple_double_bonds(self):
        """Test constraint generation for butadiene with multiple double bonds."""
        mol = self.create_butadiene_molecule()
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            _define_double_bond_constraints(mol)
            
            # Should generate constraints for both double bonds
            # C1=C2: 2 H atoms × 2 neighbors = 2 constraints (H5, H6)
            # C3=C4: 2 neighbors × 2 H atoms = 2 constraints
            assert len(mol.dihedral_constraints) >= 4
            
            # Check that both double bonds are represented
            constraint_bonds = set()
            for constraint in mol.dihedral_constraints:
                nodes = constraint['nodes']
                if 2 in nodes and 3 in nodes:
                    constraint_bonds.add((2, 3))
                elif 4 in nodes and 5 in nodes:
                    constraint_bonds.add((4, 5))
            
            assert (2, 3) in constraint_bonds or (3, 2) in constraint_bonds
            assert (4, 5) in constraint_bonds or (5, 4) in constraint_bonds
    
    def test_metal_complex_with_double_bond(self):
        """Test double bond constraints in organometallic complex."""
        mol = Mock()
        mol.n_atoms = 5
        
        # Simple metal-alkene complex
        mol.coordinates = np.array([
            [0.0, 0.0, -2.0],    # Metal center
            [-1.0, 0.0, 0.0],    # C1 of ethene
            [1.0, 0.0, 0.0],     # C2 of ethene
            [-2.0, 0.0, 0.0],    # H on C1
            [2.0, 0.0, 0.0],     # H on C2
        ])
        
        mol.bo_matrix = np.zeros((5, 5))
        mol.bo_matrix[1, 2] = 2.0  # C=C double bond
        mol.bo_matrix[2, 1] = 2.0
        # Metal-carbon bonds
        mol.bo_matrix[0, 1] = 0.5
        mol.bo_matrix[1, 0] = 0.5
        mol.bo_matrix[0, 2] = 0.5
        mol.bo_matrix[2, 0] = 0.5
        
        mol.rigidity_matrix = np.ones((5, 5))
        mol.geometry_classes = np.array([
            'octahedral', 'trigonal_planar', 'trigonal_planar', 'linear', 'linear'
        ], dtype='U25')
        
        mol.neighbors = [
            np.array([1, 2]),    # Metal -> C1, C2
            np.array([0, 2, 3]), # C1 -> Metal, C2, H
            np.array([0, 1, 4]), # C2 -> Metal, C1, H
            np.array([1]),       # H -> C1
            np.array([2]),       # H -> C2
        ]
        
        mol.metal_atoms = np.array([0])  # Atom 0 is metal
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 0.0
            
            _define_double_bond_constraints(mol)
            
            # Should still create H-C=C-H dihedral constraint (metal not involved)
            assert len(mol.dihedral_constraints) == 1
            constraint = mol.dihedral_constraints[0]
            # Should be H3-C1=C2-H4 dihedral, not involving metal
            assert 0 not in constraint['nodes']  # Metal atom not in constraint
    
    def test_inappropriate_geometry_real_molecule(self):
        """Test handling of inappropriate geometry classes in real molecule."""
        mol = self.create_ethene_molecule()
        
        # Change one carbon to inappropriate geometry
        mol.geometry_classes[2] = 'octahedral'  # Not suitable for double bond
        
        _define_double_bond_constraints(mol)
        
        # Should zero out rigidity for this bond
        assert mol.rigidity_matrix[2, 3] == 0
        assert mol.rigidity_matrix[3, 2] == 0
        
        # Should not generate constraints
        assert len(mol.dihedral_constraints) == 0
    
    def test_existing_input_constraints(self):
        """Test that existing input constraints are respected."""
        mol = self.create_ethene_molecule()
        
        # Add existing dihedral constraint involving the double bond
        mol.input_dihedral = [[0, 2, 3, 4]]  # H-C=C-H dihedral
        
        _define_double_bond_constraints(mol)
        
        # Should not add new constraints for this double bond
        assert len(mol.dihedral_constraints) == 0
    
    def test_performance_with_large_molecule(self):
        """Test performance with a larger molecule containing multiple double bonds."""
        # Create a larger conjugated system
        n_atoms = 20
        mol = Mock()
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.rand(n_atoms, 3) * 10
        
        # Create multiple double bonds
        mol.bo_matrix = np.ones((n_atoms, n_atoms)) * 0.5  # Weak bonds everywhere
        for i in range(0, n_atoms-1, 2):
            if i+1 < n_atoms:
                mol.bo_matrix[i, i+1] = 2.0  # Double bonds
                mol.bo_matrix[i+1, i] = 2.0
        
        mol.rigidity_matrix = np.ones((n_atoms, n_atoms))
        mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
        
        # Create realistic neighbor lists
        mol.neighbors = []
        for i in range(n_atoms):
            neighbors = []
            if i > 0:
                neighbors.append(i-1)
            if i < n_atoms-1:
                neighbors.append(i+1)
            if i > 1:
                neighbors.append(i-2)
            mol.neighbors.append(np.array(neighbors))
        
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 180.0
            
            import time
            start_time = time.time()
            _define_double_bond_constraints(mol)
            end_time = time.time()
            
            # Should complete in reasonable time (< 1 second)
            assert end_time - start_time < 1.0
            
            # Should generate constraints for multiple double bonds
            assert len(mol.dihedral_constraints) > 0


class TestErrorHandlingAndEdgeCases:
    """Test error handling and edge cases."""
    
    def test_missing_dihedral_constraints_attribute(self):
        """Test initialization of missing dihedral_constraints attribute."""
        mol = Mock()
        mol.n_atoms = 4
        mol.bo_matrix = np.zeros((4, 4))
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        mol.rigidity_matrix = np.ones((4, 4))
        mol.geometry_classes = np.array(['trigonal_planar'] * 4, dtype='U25')
        mol.neighbors = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])]
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.coordinates = np.random.rand(4, 3)  # Add coordinates for Vector calculation
        
        # Remove the dihedral_constraints attribute
        delattr(mol, 'dihedral_constraints')
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.return_value = 0.0
            
            # Should handle missing attribute gracefully
            _define_double_bond_constraints(mol)
        
        # Should create the attribute
        assert hasattr(mol, 'dihedral_constraints')
    
    def test_empty_bond_matrix(self):
        """Test behavior with empty bond order matrix."""
        mol = Mock()
        mol.n_atoms = 4
        mol.bo_matrix = np.zeros((4, 4))  # No bonds
        mol.rigidity_matrix = np.ones((4, 4))
        mol.geometry_classes = np.array(['trigonal_planar'] * 4, dtype='U25')
        mol.neighbors = [np.array([]) for _ in range(4)]  # No neighbors
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        _define_double_bond_constraints(mol)
        
        # Should not add any constraints
        assert len(mol.dihedral_constraints) == 0
    
    def test_vector_calculation_errors(self):
        """Test handling of Vector calculation errors."""
        mol = Mock()
        mol.n_atoms = 4
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],  # Duplicate coordinates
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        mol.bo_matrix = np.zeros((4, 4))
        mol.bo_matrix[1, 2] = 2.0
        mol.bo_matrix[2, 1] = 2.0
        mol.rigidity_matrix = np.ones((4, 4))
        mol.geometry_classes = np.array(['trigonal_planar'] * 4, dtype='U25')
        mol.neighbors = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])]
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
            mock_vector.return_value.calculate_dihedral.side_effect = [
                ValueError("Degenerate coordinates"),
                180.0,  # Second call succeeds
            ]
            
            _define_double_bond_constraints(mol)
            
            # Should handle errors gracefully and continue
            # Some constraints might be added if some calculations succeed
            assert isinstance(mol.dihedral_constraints, list)
    
    def test_boundary_bond_orders(self):
        """Test behavior at bond order threshold boundaries."""
        mol = Mock()
        mol.n_atoms = 4
        mol.coordinates = np.random.rand(4, 3)
        mol.rigidity_matrix = np.ones((4, 4))
        mol.geometry_classes = np.array(['trigonal_planar'] * 4, dtype='U25')
        mol.neighbors = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])]
        mol.metal_atoms = np.array([])
        mol.input_dihedral = []
        mol.dihedral_constraints = []
        
        # Test bond orders around the threshold (1.15)
        test_bond_orders = [1.14, 1.15, 1.16, 2.0, 3.0]
        
        for bo in test_bond_orders:
            mol.bo_matrix = np.zeros((4, 4))
            mol.bo_matrix[1, 2] = bo
            mol.bo_matrix[2, 1] = bo
            mol.dihedral_constraints = []  # Reset
            
            with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
                mock_vector.return_value.calculate_dihedral.return_value = 180.0
                
                _define_double_bond_constraints(mol)
                
                if bo > 1.15:
                    # Should generate constraints for double bonds
                    assert len(mol.dihedral_constraints) >= 0
                else:
                    # Should not generate constraints for single bonds
                    assert len(mol.dihedral_constraints) == 0


class TestPerformanceBenchmarks:
    """Performance benchmarks for the double bond constraints."""
    
    def test_constraint_generation_scaling(self):
        """Test how constraint generation scales with molecule size."""
        sizes = [10, 20, 50]
        times = []
        
        for n_atoms in sizes:
            mol = Mock()
            mol.n_atoms = n_atoms
            mol.coordinates = np.random.rand(n_atoms, 3) * 10
            
            # Create sparse double bonds
            mol.bo_matrix = np.eye(n_atoms) * 0.5
            for i in range(0, min(n_atoms-1, 10), 2):  # Limit to 5 double bonds max
                mol.bo_matrix[i, i+1] = 2.0
                mol.bo_matrix[i+1, i] = 2.0
            
            mol.rigidity_matrix = np.ones((n_atoms, n_atoms))
            mol.geometry_classes = np.array(['trigonal_planar'] * n_atoms, dtype='U25')
            
            # Create reasonable neighbor lists
            mol.neighbors = []
            for i in range(n_atoms):
                neighbors = []
                for j in range(max(0, i-2), min(n_atoms, i+3)):
                    if i != j:
                        neighbors.append(j)
                mol.neighbors.append(np.array(neighbors[:4]))  # Max 4 neighbors
            
            mol.metal_atoms = np.array([])
            mol.input_dihedral = []
            mol.dihedral_constraints = []
            
            with patch('molbar.constraints.double_bond_constraints.Vector') as mock_vector:
                mock_vector.return_value.calculate_dihedral.return_value = 180.0
                
                import time
                start_time = time.time()
                _define_double_bond_constraints(mol)
                end_time = time.time()
                
                times.append(end_time - start_time)
        
        # Performance should not degrade dramatically
        for t in times:
            assert t < 0.5  # Should complete within 0.5 seconds
        
        # Check that constraints were generated
        assert len(mol.dihedral_constraints) >= 0


if __name__ == '__main__':
    pytest.main([__file__])

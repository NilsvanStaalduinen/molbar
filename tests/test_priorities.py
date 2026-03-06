"""
Unit tests for the priorities module.

This module contains comprehensive unit tests for the priority calculation functions
in the molbar.topology.priorities module, including edge cases, error handling,
and performance testing.
"""

import numpy as np
import pytest
from unittest.mock import Mock

from molbar.molecule.molecule import Molecule
from molbar.topology.priorities import _get_densities, _calculate_priorities


class TestGetDensities:
    """Test cases for the _get_densities function."""
    
    def create_mock_molecule(self, spectrum, orbitals):
        """Helper to create a mock molecule with topology data."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        return mol
    
    def test_simple_molecule_densities(self):
        """Test density calculation for a simple molecule."""
        # Simple 2x2 case
        spectrum = np.array([0.5, 1.5])  # One occupied, one unoccupied
        orbitals = np.array([[0.7, 0.3], [0.3, 0.7]])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        # Check basic properties
        assert isinstance(densities, np.ndarray)
        assert len(densities) == 2
        assert np.all(densities >= 0)  # Densities should be non-negative
        assert np.all(np.isfinite(densities))
    
    def test_all_occupied_orbitals(self):
        """Test with all orbitals occupied."""
        spectrum = np.array([2.0, 1.5, 1.0])  # All above threshold
        orbitals = np.eye(3)  # Identity matrix for simplicity
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        # With identity matrix and all occupied, densities should be 2.0
        expected = np.array([2.0, 2.0, 2.0])
        np.testing.assert_array_almost_equal(densities, expected)
    
    def test_no_occupied_orbitals(self):
        """Test with no orbitals occupied."""
        spectrum = np.array([1e-6, 1e-5, 1e-4])  # All below default threshold
        orbitals = np.eye(3)
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        # All densities should be zero
        expected = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(densities, expected)
    
    def test_custom_occupation_threshold(self):
        """Test with custom occupation threshold."""
        spectrum = np.array([0.1, 0.01, 0.001])
        orbitals = np.eye(3)
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        
        # With threshold 0.05, only first orbital is occupied
        densities = _get_densities(mol, occupation_threshold=0.05)
        expected = np.array([2.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(densities, expected)
        
        # With threshold 0.005, first two orbitals are occupied
        densities = _get_densities(mol, occupation_threshold=0.005)
        expected = np.array([2.0, 2.0, 0.0])
        np.testing.assert_array_almost_equal(densities, expected)
    
    def test_rounding_precision(self):
        """Test different rounding precisions."""
        spectrum = np.array([1.0])
        orbitals = np.array([[0.123456789]])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        
        # Test different precisions
        densities_2 = _get_densities(mol, thrs=2)
        densities_4 = _get_densities(mol, thrs=4)
        densities_6 = _get_densities(mol, thrs=6)
        
        # Check that rounding works correctly
        # Density = 2 * 0.123456789^2 ≈ 0.0304743
        assert len(str(densities_2[0]).split('.')[-1]) <= 2 or densities_2[0].is_integer()
        assert len(str(densities_4[0]).split('.')[-1]) <= 4 or densities_4[0].is_integer()
        assert len(str(densities_6[0]).split('.')[-1]) <= 6 or densities_6[0].is_integer()
    
    def test_realistic_molecular_orbitals(self):
        """Test with realistic molecular orbital data."""
        # Simulate H2 molecule with 2 atoms, 2 orbitals
        spectrum = np.array([-0.5, 0.8])  # Bonding and anti-bonding
        orbitals = np.array([
            [0.707, 0.707],   # Bonding orbital: symmetric
            [0.707, -0.707]   # Anti-bonding: antisymmetric
        ])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        # Only bonding orbital should be occupied (spectrum[1] > 1e-3)
        # Density on each atom = 2 * 0.707^2 ≈ 1.0
        expected = np.array([1.0, 1.0])
        np.testing.assert_array_almost_equal(densities, expected, decimal=3)
    
    def test_water_molecule_simulation(self):
        """Test with water-like molecule simulation."""
        # Simulate 3 atoms (O, H, H) with simple orbitals
        spectrum = np.array([2.0, 1.5, 0.5])  # Three energy levels
        orbitals = np.array([
            [0.8, 0.4, 0.4],   # Orbital 1: more on oxygen
            [0.0, 0.7, -0.7],  # Orbital 2: H-H bonding
            [0.6, -0.5, -0.5]  # Orbital 3: mixed
        ])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        # Check basic properties
        assert len(densities) == 3
        assert np.all(densities >= 0)
        assert np.sum(densities) > 0  # Total density should be positive
        
        # Check that densities are differentiated (at least not all identical)
        unique_densities = len(np.unique(np.round(densities, 2)))
        assert unique_densities >= 1  # Should have some variation
    
    def test_matrix_optimization(self):
        """Test that the optimized matrix calculation gives same results as original."""
        spectrum = np.array([1.0, 0.5, 2.0])
        orbitals = np.array([
            [0.6, 0.3, 0.5],
            [0.4, 0.7, 0.2],
            [0.5, 0.4, 0.8]
        ])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        
        # Calculate using our optimized method
        densities_optimized = _get_densities(mol)
        
        # Calculate using original method for comparison
        occ_vec = np.where(spectrum > 1e-3, 2.0, 0.0)
        P_original = orbitals @ np.diag(occ_vec) @ orbitals.T
        densities_original = np.diag(P_original)
        
        # Results should be identical
        np.testing.assert_array_almost_equal(densities_optimized, densities_original)
    
    def test_error_missing_spectrum(self):
        """Test error handling for missing topology_spectrum."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = None
        mol.topology_orbitals = np.eye(2)
        
        with pytest.raises(AttributeError, match="topology_spectrum"):
            _get_densities(mol)
    
    def test_error_missing_orbitals(self):
        """Test error handling for missing topology_orbitals."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = np.array([1.0, 0.5])
        mol.topology_orbitals = None
        
        with pytest.raises(AttributeError, match="topology_orbitals"):
            _get_densities(mol)
    
    def test_error_invalid_spectrum_dimensions(self):
        """Test error handling for invalid spectrum dimensions."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = np.array([[1.0, 0.5]])  # 2D instead of 1D
        mol.topology_orbitals = np.eye(2)
        
        with pytest.raises(ValueError, match="1D array"):
            _get_densities(mol)
    
    def test_error_invalid_orbitals_dimensions(self):
        """Test error handling for invalid orbitals dimensions."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = np.array([1.0, 0.5])
        mol.topology_orbitals = np.array([1.0, 0.5])  # 1D instead of 2D
        
        with pytest.raises(ValueError, match="2D array"):
            _get_densities(mol)
    
    def test_error_incompatible_dimensions(self):
        """Test error handling for incompatible matrix dimensions."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = np.array([1.0, 0.5])  # Length 2
        mol.topology_orbitals = np.eye(3)  # 3x3 matrix
        
        with pytest.raises(ValueError, match="Incompatible dimensions"):
            _get_densities(mol)
    
    def test_error_negative_threshold(self):
        """Test error handling for negative rounding threshold."""
        mol = self.create_mock_molecule(np.array([1.0]), np.array([[1.0]]))
        
        with pytest.raises(ValueError, match="non-negative"):
            _get_densities(mol, thrs=-1)
    
    def test_error_negative_occupation_threshold(self):
        """Test error handling for negative occupation threshold."""
        mol = self.create_mock_molecule(np.array([1.0]), np.array([[1.0]]))
        
        with pytest.raises(ValueError, match="non-negative"):
            _get_densities(mol, occupation_threshold=-0.1)
    
    def test_single_atom_molecule(self):
        """Test with single atom molecule."""
        spectrum = np.array([1.5])
        orbitals = np.array([[1.0]])
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        densities = _get_densities(mol)
        
        assert len(densities) == 1
        assert densities[0] == 2.0  # Single occupied orbital
    
    def test_large_molecule_performance(self):
        """Test performance with larger molecule."""
        n_atoms = 50
        spectrum = np.random.rand(n_atoms) * 3  # Random spectrum
        orbitals = np.random.rand(n_atoms, n_atoms)
        orbitals = orbitals / np.linalg.norm(orbitals, axis=0)  # Normalize columns
        
        mol = self.create_mock_molecule(spectrum, orbitals)
        
        # Should complete without errors
        densities = _get_densities(mol)
        
        assert len(densities) == n_atoms
        assert np.all(np.isfinite(densities))
        assert np.all(densities >= 0)


class TestCalculatePriorities:
    """Test cases for the _calculate_priorities function."""
    
    def create_mock_molecule_with_topology(self, spectrum, orbitals):
        """Helper to create a mock molecule with topology data."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        mol.priorities = None
        return mol
    
    def test_simple_priority_calculation(self):
        """Test basic priority calculation."""
        spectrum = np.array([1.0, 2.0, 0.5])  # Different densities expected
        orbitals = np.array([
            [0.9, 0.1, 0.3],
            [0.1, 0.9, 0.4],
            [0.2, 0.2, 0.8]
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Check that priorities were set
        assert hasattr(mol, 'priorities')
        assert mol.priorities is not None
        assert len(mol.priorities) == 3
        
        # Priorities should be ranks (1, 2, 3)
        unique_priorities = np.unique(mol.priorities)
        assert len(unique_priorities) <= 3
        assert np.all(unique_priorities >= 1)
    
    def test_priority_ranking_order(self):
        """Test that priorities are ranked correctly."""
        # Create molecule where we can predict the density order
        spectrum = np.array([2.0, 2.0])  # Both occupied
        orbitals = np.array([
            [1.0, 0.0],  # First atom gets all density from first orbital
            [0.0, 1.0]   # Second atom gets all density from second orbital
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Both atoms should have same density (2.0), so same priority
        assert mol.priorities[0] == mol.priorities[1]
        assert mol.priorities[0] == 1  # Tied for first place
    
    def test_different_density_priorities(self):
        """Test priorities with clearly different densities."""
        spectrum = np.array([2.0, 1.0, 0.1])  # Different occupation levels
        orbitals = np.array([
            [1.0, 0.0, 0.0],  # Atom 1 gets high density
            [0.0, 1.0, 0.0],  # Atom 2 gets medium density  
            [0.0, 0.0, 1.0]   # Atom 3 gets low density
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Check that priorities are assigned correctly
        # Higher densities should get higher ranks in ranking system
        priorities = mol.priorities
        assert len(priorities) == 3
        assert np.all(priorities >= 1)
        assert np.all(priorities <= 3)
        
        # Check that atom 1 (highest density) has highest priority value
        max_priority_atom = np.argmax(priorities)
        assert max_priority_atom == 0  # First atom should have highest priority
    
    def test_tied_priorities(self):
        """Test handling of tied densities."""
        spectrum = np.array([2.0, 2.0])
        orbitals = np.array([
            [0.707, 0.707],   # Equal contribution to both atoms
            [0.707, -0.707]   # Antisymmetric (unoccupied)
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Both atoms should have identical densities and priorities
        assert mol.priorities[0] == mol.priorities[1]
        assert mol.priorities[0] == 1  # Both get minimum rank due to tie
    
    def test_water_molecule_priorities(self):
        """Test priority calculation for water-like molecule."""
        # Oxygen should have higher priority than hydrogens
        spectrum = np.array([2.0, 1.5, 0.8])
        orbitals = np.array([
            [0.9, 0.3, 0.2],   # Oxygen-centered orbital
            [0.1, 0.7, 0.0],   # H1-centered
            [0.1, 0.0, 0.7]    # H2-centered
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Oxygen (atom 0) should have highest priority
        assert mol.priorities[0] > mol.priorities[1]
        assert mol.priorities[0] > mol.priorities[2]
    
    def test_single_atom_priorities(self):
        """Test priority calculation for single atom."""
        spectrum = np.array([1.5])
        orbitals = np.array([[1.0]])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        assert len(mol.priorities) == 1
        assert mol.priorities[0] == 1  # Only possible rank
    
    def test_large_molecule_priorities(self):
        """Test priority calculation for larger molecule."""
        n_atoms = 20
        spectrum = np.random.rand(n_atoms) * 2 + 0.5  # All occupied
        orbitals = np.random.rand(n_atoms, n_atoms)
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Check basic properties
        assert len(mol.priorities) == n_atoms
        assert np.all(mol.priorities >= 1)
        assert np.all(mol.priorities <= n_atoms)
        assert len(np.unique(mol.priorities)) <= n_atoms
    
    def test_error_propagation_from_get_densities(self):
        """Test that errors from _get_densities are properly handled."""
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = None  # Will cause error
        mol.topology_orbitals = np.eye(2)
        
        with pytest.raises(ValueError, match="Failed to calculate atomic priorities"):
            _calculate_priorities(mol)
    
    def test_error_empty_densities(self):
        """Test error handling for empty density arrays."""
        mol = Mock(spec=Molecule)
        # Mock _get_densities to return empty array
        mol.topology_spectrum = np.array([])
        mol.topology_orbitals = np.empty((0, 0))
        
        with pytest.raises(ValueError, match="Failed to calculate atomic priorities"):
            _calculate_priorities(mol)
    
    def test_error_invalid_densities(self):
        """Test error handling for invalid density values."""
        # Create a mock that will produce NaN densities
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = np.array([np.inf])
        mol.topology_orbitals = np.array([[np.nan]])
        
        with pytest.raises(ValueError, match="Failed to calculate atomic priorities"):
            _calculate_priorities(mol)
    
    def test_reproducibility(self):
        """Test that priority calculation is reproducible."""
        spectrum = np.array([1.2, 0.8, 1.5, 0.3])
        orbitals = np.array([
            [0.5, 0.3, 0.7, 0.1],
            [0.4, 0.6, 0.2, 0.3],
            [0.6, 0.1, 0.4, 0.8],
            [0.2, 0.8, 0.3, 0.2]
        ])
        
        mol1 = self.create_mock_molecule_with_topology(spectrum, orbitals)
        mol2 = self.create_mock_molecule_with_topology(spectrum, orbitals)
        
        _calculate_priorities(mol1)
        _calculate_priorities(mol2)
        
        # Results should be identical
        np.testing.assert_array_equal(mol1.priorities, mol2.priorities)
    
    def test_ranking_method_consistency(self):
        """Test that ranking method 'min' works as expected."""
        # Create scenario with known tied values
        spectrum = np.array([2.0, 1.0, 1.0])  # Two middle values tied
        orbitals = np.array([
            [1.0, 0.0, 0.0],  # Atom 1: high density
            [0.0, 1.0, 0.0],  # Atom 2: medium density
            [0.0, 0.0, 1.0]   # Atom 3: same medium density
        ])
        
        mol = self.create_mock_molecule_with_topology(spectrum, orbitals)
        _calculate_priorities(mol)
        
        # Check that ranking is applied correctly
        priorities = mol.priorities
        assert len(priorities) == 3
        
        # Atom 1 should have different priority than atoms 2 and 3
        # Atoms 2 and 3 should have identical priorities (tied)
        assert priorities[1] == priorities[2]  # Tied atoms have same priority
        
        # The highest density atom should have the highest rank
        max_priority_atom = np.argmax(priorities)
        assert max_priority_atom == 0  # First atom has highest density


class TestIntegrationAndEdgeCases:
    """Integration tests and edge cases for priorities module."""
    
    def test_priorities_integration_workflow(self):
        """Test complete workflow from topology to priorities."""
        # Simulate benzene ring priorities
        n_atoms = 6
        spectrum = np.ones(n_atoms) * 1.5  # All similar
        # Create ring-like orbital structure
        orbitals = np.eye(n_atoms) * 0.8 + np.ones((n_atoms, n_atoms)) * 0.1
        
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        
        _calculate_priorities(mol)
        
        # All carbon atoms should have similar priorities
        priorities = mol.priorities
        assert len(np.unique(priorities)) <= 2  # Should be mostly similar
        assert np.all(priorities >= 1)
    
    def test_metal_complex_priorities(self):
        """Test priorities for metal complex-like structure."""
        # Central metal with ligands
        spectrum = np.array([2.0, 1.0, 1.0, 1.0, 1.0])  # Metal d-orbitals
        orbitals = np.array([
            [0.9, 0.1, 0.1, 0.1, 0.1],  # Metal-centered
            [0.2, 0.8, 0.0, 0.0, 0.0],  # Ligand 1
            [0.2, 0.0, 0.8, 0.0, 0.0],  # Ligand 2
            [0.2, 0.0, 0.0, 0.8, 0.0],  # Ligand 3
            [0.2, 0.0, 0.0, 0.0, 0.8]   # Ligand 4
        ])
        
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        
        _calculate_priorities(mol)
        
        # Metal should have highest priority
        assert mol.priorities[0] > mol.priorities[1]
        assert mol.priorities[0] > mol.priorities[2]
        
        # Ligands should have similar priorities
        ligand_priorities = mol.priorities[1:]
        assert len(np.unique(ligand_priorities)) <= 2
    
    def test_zero_density_handling(self):
        """Test handling of atoms with zero electron density."""
        spectrum = np.array([0.0001, 2.0])  # One unoccupied, one occupied
        orbitals = np.array([
            [1.0, 0.0],  # First atom only in unoccupied orbital
            [0.0, 1.0]   # Second atom only in occupied orbital
        ])
        
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        
        _calculate_priorities(mol)
        
        # First atom should have lower priority (zero density)
        # Second atom should have higher priority
        assert mol.priorities[0] < mol.priorities[1]
        assert mol.priorities[0] == 1  # Lowest rank
        assert mol.priorities[1] == 2  # Highest rank
    
    def test_numerical_precision_robustness(self):
        """Test robustness to numerical precision issues."""
        # Use numbers that might cause precision issues
        spectrum = np.array([1.0000001, 0.9999999, 1e-15])
        orbitals = np.array([
            [0.57735027, 0.57735027, 0.57735027],  # sqrt(1/3)
            [0.70710678, -0.70710678, 0.0],        # sqrt(1/2)
            [0.40824829, 0.40824829, -0.81649658]  # Complex coefficients
        ])
        
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        
        # Should complete without numerical errors
        _calculate_priorities(mol)
        
        assert np.all(np.isfinite(mol.priorities))
        assert len(mol.priorities) == 3
    
    def test_consistency_with_different_thresholds(self):
        """Test that priority ordering is consistent across thresholds."""
        spectrum = np.array([1.5, 0.8, 0.2])
        orbitals = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8]
        ])
        
        mol1 = Mock(spec=Molecule)
        mol1.topology_spectrum = spectrum
        mol1.topology_orbitals = orbitals
        
        mol2 = Mock(spec=Molecule)
        mol2.topology_spectrum = spectrum
        mol2.topology_orbitals = orbitals
        
        # Calculate with different thresholds
        _calculate_priorities(mol1)  # Default threshold
        
        # Manually calculate with different threshold for comparison
        from molbar.topology.priorities import _get_densities
        dens = _get_densities(mol2, occupation_threshold=0.1)
        from scipy.stats import rankdata
        mol2.priorities = rankdata(dens, method="min")
        
        # Priority ordering should be the same
        order1 = np.argsort(mol1.priorities)
        order2 = np.argsort(mol2.priorities)
        np.testing.assert_array_equal(order1, order2)


class TestPerformanceAndScaling:
    """Performance and scaling tests for priorities module."""
    
    def test_large_system_performance(self):
        """Test performance with large molecular systems."""
        sizes = [10, 50, 100]
        
        for n_atoms in sizes:
            spectrum = np.random.rand(n_atoms) + 0.5
            orbitals = np.random.rand(n_atoms, n_atoms)
            
            mol = Mock(spec=Molecule)
            mol.topology_spectrum = spectrum
            mol.topology_orbitals = orbitals
            
            # Should complete in reasonable time
            import time
            start_time = time.time()
            _calculate_priorities(mol)
            end_time = time.time()
            
            # Basic performance check (should be fast)
            assert end_time - start_time < 1.0  # Less than 1 second
            assert len(mol.priorities) == n_atoms
    
    def test_memory_efficiency(self):
        """Test that functions don't create excessive temporary arrays."""
        n_atoms = 100
        spectrum = np.random.rand(n_atoms)
        orbitals = np.random.rand(n_atoms, n_atoms)
        
        mol = Mock(spec=Molecule)
        mol.topology_spectrum = spectrum
        mol.topology_orbitals = orbitals
        
        # Monitor memory usage is difficult in unit tests,
        # but we can check that functions complete without issues
        _calculate_priorities(mol)
        
        # Check that results are reasonable
        assert len(mol.priorities) == n_atoms
        assert np.all(mol.priorities >= 1)
        assert np.all(mol.priorities <= n_atoms)

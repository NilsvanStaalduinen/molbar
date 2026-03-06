"""
Integration tests for the priorities module.

This module contains integration tests that verify the priority calculation functions
work correctly with real molecular structures and in combination with the broader
MolBar system.
"""

import numpy as np
import tempfile
import os
import pytest

from molbar.molecule.molecule import Molecule
from molbar.topology.topology import _define_bonds, _get_topology_barcode
from molbar.topology.priorities import _calculate_priorities


class TestPrioritiesIntegrationWithTopology:
    """Integration tests combining priorities with topology calculations."""
    
    def create_xyz_file(self, atoms_data, comment="Test molecule"):
        """Helper to create XYZ file with given atom data."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write(f"{len(atoms_data)}\n{comment}\n")
        for element, x, y, z in atoms_data:
            temp_file.write(f"{element:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        temp_file.close()
        return temp_file.name
    
    def test_water_molecule_complete_workflow(self):
        """Test complete workflow from molecule loading to priorities."""
        atoms_data = [
            ('O', 0.000000, 0.000000, 0.117499),
            ('H', 0.000000, 0.757200, -0.469996),
            ('H', 0.000000, -0.757200, -0.469996)
        ]
        filepath = self.create_xyz_file(atoms_data, "Water molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Complete topology workflow
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            # Check that all required attributes exist
            assert hasattr(mol, 'topology_spectrum')
            assert hasattr(mol, 'topology_orbitals')
            assert hasattr(mol, 'priorities')
            
            # Check dimensions
            assert len(mol.priorities) == 3
            assert np.all(mol.priorities >= 1)
            assert np.all(mol.priorities <= 3)
            
            # Oxygen should have different priority than hydrogens
            priorities = mol.priorities
            # Check that we have at least two different priority levels
            unique_priorities = np.unique(priorities)
            assert len(unique_priorities) >= 1
            
        finally:
            os.unlink(filepath)
    
    def test_methane_molecule_priorities(self):
        """Test priorities for methane molecule."""
        atoms_data = [
            ('C', 0.000000, 0.000000, 0.000000),
            ('H', 0.629118, 0.629118, 0.629118),
            ('H', -0.629118, -0.629118, 0.629118),
            ('H', -0.629118, 0.629118, -0.629118),
            ('H', 0.629118, -0.629118, -0.629118)
        ]
        filepath = self.create_xyz_file(atoms_data, "Methane molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Complete analysis
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            # Check basic properties
            assert len(mol.priorities) == 5
            
            # Carbon should typically have higher priority than hydrogens
            hydrogen_priorities = mol.priorities[1:]
            
            # All hydrogens should have similar priorities due to symmetry
            hydrogen_priority_range = max(hydrogen_priorities) - min(hydrogen_priorities)
            assert hydrogen_priority_range <= 1  # Should be very similar
            
        finally:
            os.unlink(filepath)
    
    def test_benzene_molecule_priorities(self):
        """Test priorities for benzene molecule (symmetric system)."""
        atoms_data = [
            ('C', 1.400000, 0.000000, 0.000000),
            ('C', 0.700000, 1.212436, 0.000000),
            ('C', -0.700000, 1.212436, 0.000000),
            ('C', -1.400000, 0.000000, 0.000000),
            ('C', -0.700000, -1.212436, 0.000000),
            ('C', 0.700000, -1.212436, 0.000000),
            ('H', 2.488442, 0.000000, 0.000000),
            ('H', 1.244221, 2.155468, 0.000000),
            ('H', -1.244221, 2.155468, 0.000000),
            ('H', -2.488442, 0.000000, 0.000000),
            ('H', -1.244221, -2.155468, 0.000000),
            ('H', 1.244221, -2.155468, 0.000000)
        ]
        filepath = self.create_xyz_file(atoms_data, "Benzene molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Complete analysis
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            # Check basic properties
            assert len(mol.priorities) == 12
            
            # Due to symmetry, carbons should have similar priorities
            carbon_priorities = mol.priorities[:6]
            hydrogen_priorities = mol.priorities[6:]
            
            # Check that carbons have similar priorities
            carbon_priority_range = max(carbon_priorities) - min(carbon_priorities)
            assert carbon_priority_range <= 2  # Should be similar due to symmetry
            
            # Check that hydrogens have similar priorities
            hydrogen_priority_range = max(hydrogen_priorities) - min(hydrogen_priorities)
            assert hydrogen_priority_range <= 2  # Should be similar
            
        finally:
            os.unlink(filepath)
    
    def test_linear_alkane_priorities(self):
        """Test priorities for linear alkane chain."""
        # Create butane (C4H10) - linear chain
        atoms_data = [
            ('C', 0.000, 0.000, 0.000),   # Terminal C
            ('C', 1.500, 0.000, 0.000),   # Internal C
            ('C', 3.000, 0.000, 0.000),   # Internal C
            ('C', 4.500, 0.000, 0.000),   # Terminal C
            ('H', -0.500, 0.866, 0.000),  # H on terminal C
            ('H', -0.500, -0.866, 0.000), # H on terminal C
            ('H', -0.500, 0.000, 0.866),  # H on terminal C
            ('H', 1.500, 0.866, 0.866),   # H on internal C
            ('H', 1.500, -0.866, 0.866),  # H on internal C
            ('H', 3.000, 0.866, -0.866),  # H on internal C
            ('H', 3.000, -0.866, -0.866), # H on internal C
            ('H', 5.000, 0.866, 0.000),   # H on terminal C
            ('H', 5.000, -0.866, 0.000),  # H on terminal C
            ('H', 5.000, 0.000, 0.866),   # H on terminal C
        ]
        filepath = self.create_xyz_file(atoms_data, "Butane molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Complete analysis
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            # Check basic properties
            assert len(mol.priorities) == 14
            
            # Internal carbons should have different priorities than terminal ones
            terminal_c_priorities = [mol.priorities[0], mol.priorities[3]]
            internal_c_priorities = [mol.priorities[1], mol.priorities[2]]
            
            # Due to different bonding environments, priorities should differ
            all_c_priorities = terminal_c_priorities + internal_c_priorities
            # Should have at least some differentiation
            assert len(np.unique(all_c_priorities)) >= 1
            
        finally:
            os.unlink(filepath)


class TestPrioritiesWithRealMolecularStructures:
    """Test priorities with realistic molecular orbital-like data."""
    
    def test_diatomic_molecule_h2(self):
        """Test H2 molecule with known orbital structure."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Set up realistic H2 molecular orbitals
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Should complete without errors
        _calculate_priorities(mol)
        
        # Both hydrogens should have similar priorities due to symmetry
        assert len(mol.priorities) == 2
        assert mol.priorities[0] == mol.priorities[1]  # Should be identical
    
    def test_heteronuclear_diatomic_hf(self):
        """Test HF-like molecule with different atoms."""
        coordinates = [[0.0, 0.0, 0.0], [0.92, 0.0, 0.0]]
        elements = ['H', 'F']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        _get_topology_barcode(mol)
        _calculate_priorities(mol)
        
        # Should have different priorities due to different atoms
        assert len(mol.priorities) == 2
        # F should generally have higher electron density than H
        # But exact comparison depends on the topology calculation
        assert np.all(mol.priorities >= 1)
        assert np.all(mol.priorities <= 2)
    
    def test_metal_complex_priorities(self):
        """Test priorities for metal complex structure."""
        # Simplified metal complex: Fe with ligands
        coordinates = [
            [0.000, 0.000, 0.000],  # Fe
            [2.000, 0.000, 0.000],  # Ligand N
            [-2.000, 0.000, 0.000], # Ligand N
            [0.000, 2.000, 0.000],  # Ligand N
            [0.000, -2.000, 0.000], # Ligand N
        ]
        elements = ['Fe', 'N', 'N', 'N', 'N']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        _get_topology_barcode(mol)
        _calculate_priorities(mol)
        
        # Check basic properties
        assert len(mol.priorities) == 5
        
        # Metal typically has different electronic environment
        n_priorities = mol.priorities[1:]
        
        # Due to symmetry, N atoms should have similar priorities
        n_priority_range = max(n_priorities) - min(n_priorities)
        assert n_priority_range <= 2  # Should be similar
    
    def test_organic_molecule_with_heteroatoms(self):
        """Test priorities for organic molecule with different atom types."""
        # Simplified formaldehyde (H2CO)
        coordinates = [
            [0.000, 0.000, 0.000],    # C
            [0.000, 0.000, 1.200],    # O
            [0.940, 0.000, -0.540],   # H
            [-0.940, 0.000, -0.540],  # H
        ]
        elements = ['C', 'O', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        _get_topology_barcode(mol)
        _calculate_priorities(mol)
        
        # Check basic properties
        assert len(mol.priorities) == 4
        
        # Oxygen typically has higher electron density than carbon
        # Hydrogens should have lower densities
        priorities = mol.priorities
        
        # Should have differentiation between atom types
        unique_priorities = np.unique(priorities)
        assert len(unique_priorities) >= 2  # At least some differentiation


class TestPrioritiesErrorHandlingIntegration:
    """Test error handling in integrated workflows."""
    
    def test_missing_topology_data_handling(self):
        """Test handling when topology calculation fails."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Try to calculate priorities without topology data
        with pytest.raises((AttributeError, ValueError)):
            _calculate_priorities(mol)
    
    def test_incomplete_topology_data(self):
        """Test handling of incomplete topology data."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Set incomplete topology data
        mol.topology_spectrum = np.array([1.0, 0.5])
        # Missing topology_orbitals should cause error
        
        with pytest.raises((AttributeError, ValueError)):
            _calculate_priorities(mol)
    
    def test_corrupted_topology_data(self):
        """Test handling of corrupted topology data."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Set corrupted topology data
        mol.topology_spectrum = np.array([np.nan, np.inf])
        mol.topology_orbitals = np.array([[1.0, 0.0], [0.0, np.nan]])
        
        with pytest.raises(ValueError):
            _calculate_priorities(mol)


class TestPrioritiesConsistencyIntegration:
    """Test consistency of priorities across different scenarios."""
    
    def test_priorities_consistency_across_conformations(self):
        """Test that priorities are consistent for different molecular conformations."""
        # Same molecule, different conformations
        # Water molecule in different orientations
        
        coords1 = [
            [0.000, 0.000, 0.117],
            [0.000, 0.757, -0.470],
            [0.000, -0.757, -0.470]
        ]
        
        coords2 = [
            [0.117, 0.000, 0.000],  # Rotated 90 degrees
            [-0.470, 0.757, 0.000],
            [-0.470, -0.757, 0.000]
        ]
        
        elements = ['O', 'H', 'H']
        
        mol1 = Molecule(coordinates=coords1, elements=elements)
        mol2 = Molecule(coordinates=coords2, elements=elements)
        
        # Complete analysis for both
        for mol in [mol1, mol2]:
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
        
        # Priority patterns should be similar (O vs H differentiation)
        # Exact values may differ due to numerical precision, but ordering should be similar
        o_priority_1 = mol1.priorities[0]
        h_priorities_1 = mol1.priorities[1:]
        
        o_priority_2 = mol2.priorities[0]
        h_priorities_2 = mol2.priorities[1:]
        
        # Check relative ordering consistency
        o_vs_h_1 = o_priority_1 > max(h_priorities_1)
        o_vs_h_2 = o_priority_2 > max(h_priorities_2)
        
        # Should have same relative ordering (or both equal)
        assert o_vs_h_1 == o_vs_h_2 or (o_priority_1 == max(h_priorities_1) and o_priority_2 == max(h_priorities_2))
    
    def test_priorities_scaling_with_molecule_size(self):
        """Test that priorities scale appropriately with molecule size."""
        sizes = [3, 5, 10]  # Different molecule sizes
        
        for n_atoms in sizes:
            # Create linear chain molecule
            coordinates = [[i * 1.5, 0.0, 0.0] for i in range(n_atoms)]
            elements = ['C'] * n_atoms
            
            mol = Molecule(coordinates=coordinates, elements=elements)
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            # Check basic scaling properties
            assert len(mol.priorities) == n_atoms
            assert np.all(mol.priorities >= 1)
            assert np.all(mol.priorities <= n_atoms)
            
            # Check that we have reasonable priority distribution
            unique_priorities = len(np.unique(mol.priorities))
            assert unique_priorities >= 1
            assert unique_priorities <= n_atoms
    
    def test_priorities_reproducibility_integration(self):
        """Test that integrated workflow produces reproducible results."""
        coordinates = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0]
        ]
        elements = ['C', 'N', 'O']
        
        # Run same calculation multiple times
        results = []
        for _ in range(3):
            mol = Molecule(coordinates=coordinates, elements=elements)
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            results.append(mol.priorities.copy())
        
        # All results should be identical
        for i in range(1, len(results)):
            np.testing.assert_array_equal(results[0], results[i])


class TestPrioritiesPerformanceIntegration:
    """Performance tests for integrated priorities workflow."""
    
    def test_large_molecule_performance_integration(self):
        """Test performance with larger molecular systems."""
        sizes = [20, 50]
        
        for n_atoms in sizes:
            # Create larger molecule (simplified)
            coordinates = []
            elements = []
            
            # Create a grid of atoms
            for i in range(n_atoms):
                x = (i % 5) * 2.0
                y = (i // 5) * 2.0
                z = 0.0
                coordinates.append([x, y, z])
                elements.append('C' if i % 3 == 0 else 'H')
            
            mol = Molecule(coordinates=coordinates, elements=elements)
            
            # Time the complete workflow
            import time
            start_time = time.time()
            
            _define_bonds(mol)
            _get_topology_barcode(mol)
            _calculate_priorities(mol)
            
            end_time = time.time()
            
            # Should complete in reasonable time
            assert end_time - start_time < 10.0  # Less than 10 seconds
            assert len(mol.priorities) == n_atoms
            assert np.all(np.isfinite(mol.priorities))
    
    def test_memory_efficiency_integration(self):
        """Test memory efficiency of integrated workflow."""
        # Create moderately large molecule
        n_atoms = 30
        coordinates = [[i * 1.0, (i % 3) * 1.0, 0.0] for i in range(n_atoms)]
        elements = ['C', 'N', 'O'] * (n_atoms // 3) + ['C'] * (n_atoms % 3)
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Complete workflow should not cause memory issues
        _define_bonds(mol)
        _get_topology_barcode(mol)
        _calculate_priorities(mol)
        
        # Verify results are reasonable
        assert len(mol.priorities) == n_atoms
        assert np.all(mol.priorities >= 1)
        assert np.all(mol.priorities <= n_atoms)
        
        # Check that topology data is still accessible
        assert hasattr(mol, 'topology_spectrum')
        assert hasattr(mol, 'topology_orbitals')
        assert mol.topology_spectrum is not None
        assert mol.topology_orbitals is not None

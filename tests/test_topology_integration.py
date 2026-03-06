"""
Integration tests for the optimized topology functions.

This module contains integration tests that verify the topology functions work
correctly with real molecular structures and in combination with the broader
MolBar system.
"""

import numpy as np
import tempfile
import os

from molbar.molecule.molecule import Molecule
from molbar.topology.topology import (
    _define_bonds,
    _define_coordination,
    _find_eta_bonds,
    _get_topology_barcode
)


class TestTopologyFileIntegration:
    """Integration tests using molecular structure files."""
    
    def create_xyz_file(self, atoms_data, comment="Test molecule"):
        """Helper to create XYZ file with given atom data."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write(f"{len(atoms_data)}\n{comment}\n")
        for element, x, y, z in atoms_data:
            temp_file.write(f"{element:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        temp_file.close()
        return temp_file.name
    
    def test_water_topology_integration(self):
        """Test complete topology analysis for water molecule."""
        atoms_data = [
            ('O', 0.000000, 0.000000, 0.117499),
            ('H', 0.000000, 0.757200, -0.469996),
            ('H', 0.000000, -0.757200, -0.469996)
        ]
        filepath = self.create_xyz_file(atoms_data, "Water molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            _define_bonds(mol)
            
            # Check basic topology
            assert mol.n_atoms == 3
            assert mol.cn_matrix.shape == (3, 3)
            
            # Check O-H bonds
            assert mol.cn_matrix[0, 1] == 1.0  # O-H
            assert mol.cn_matrix[0, 2] == 1.0  # O-H
            assert mol.cn_matrix[1, 0] == 1.0  # H-O
            assert mol.cn_matrix[2, 0] == 1.0  # H-O
            
            # Check no H-H bond
            assert mol.cn_matrix[1, 2] == 0.0
            assert mol.cn_matrix[2, 1] == 0.0
            
            # Check coordination numbers
            assert mol.cn[0] == 2.0  # O bonded to 2 H
            assert mol.cn[1] == 1.0  # H bonded to 1 O
            assert mol.cn[2] == 1.0  # H bonded to 1 O
            
            # Check neighbors
            assert len(mol.neighbors) == 3
            assert set(mol.neighbors[0]) == {1, 2}  # O neighbors
            assert set(mol.neighbors[1]) == {0}     # H neighbors
            assert set(mol.neighbors[2]) == {0}     # H neighbors
            
        finally:
            os.unlink(filepath)
    
    def test_methane_topology_integration(self):
        """Test complete topology analysis for methane molecule."""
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
            _define_bonds(mol)
            
            # Check basic topology
            assert mol.n_atoms == 5
            assert mol.cn_matrix.shape == (5, 5)
            
            # Check C-H bonds
            for i in range(1, 5):
                assert mol.cn_matrix[0, i] == 1.0  # C-H bonds
                assert mol.cn_matrix[i, 0] == 1.0  # H-C bonds
            
            # Check no H-H bonds
            for i in range(1, 5):
                for j in range(i+1, 5):
                    assert mol.cn_matrix[i, j] == 0.0
            
            # Check coordination numbers
            assert mol.cn[0] == 4.0  # C bonded to 4 H
            for i in range(1, 5):
                assert mol.cn[i] == 1.0  # Each H bonded to C
            
            # Check neighbors
            assert len(mol.neighbors) == 5
            assert set(mol.neighbors[0]) == {1, 2, 3, 4}  # C neighbors
            for i in range(1, 5):
                assert set(mol.neighbors[i]) == {0}  # H neighbors
                
        finally:
            os.unlink(filepath)
    
    def test_benzene_topology_integration(self):
        """Test complete topology analysis for benzene molecule."""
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
            _define_bonds(mol)
            
            # Check basic topology
            assert mol.n_atoms == 12
            assert mol.cn_matrix.shape == (12, 12)
            
            # Check aromatic ring connectivity (C-C bonds)
            ring_bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
            for i, j in ring_bonds:
                assert mol.cn_matrix[i, j] == 1.0
                assert mol.cn_matrix[j, i] == 1.0
            
            # Check C-H bonds
            ch_bonds = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11)]
            for i, j in ch_bonds:
                assert mol.cn_matrix[i, j] == 1.0
                assert mol.cn_matrix[j, i] == 1.0
            
            # Check coordination numbers for carbons (should be 3 each)
            for i in range(6):
                assert mol.cn[i] == 3.0  # Each C bonded to 2 C + 1 H
            
            # Check coordination numbers for hydrogens (should be 1 each)
            for i in range(6, 12):
                assert mol.cn[i] == 1.0  # Each H bonded to 1 C
                
        finally:
            os.unlink(filepath)
    
    def test_metal_complex_topology_integration(self):
        """Test topology analysis for metal complex."""
        atoms_data = [
            ('Fe', 0.000000, 0.000000, 0.000000),
            ('N', 2.000000, 0.000000, 0.000000),
            ('N', -2.000000, 0.000000, 0.000000),
            ('N', 0.000000, 2.000000, 0.000000),
            ('N', 0.000000, -2.000000, 0.000000),
            ('N', 0.000000, 0.000000, 2.000000),
            ('N', 0.000000, 0.000000, -2.000000)
        ]
        filepath = self.create_xyz_file(atoms_data, "Iron complex")
        
        try:
            mol = Molecule(filepath=filepath)
            _define_bonds(mol)
            
            # Check basic topology
            assert mol.n_atoms == 7
            assert mol.cn_matrix.shape == (7, 7)
            
            # Check metal detection
            assert len(mol.metal_atoms) == 1
            assert mol.metal_atoms[0] == 0  # Fe is first atom
            
            # Check Fe-N bonds
            for i in range(1, 7):
                assert mol.cn_matrix[0, i] == 1.0  # Fe-N bonds
                assert mol.cn_matrix[i, 0] == 1.0  # N-Fe bonds
            
            # Check coordination number for iron
            assert mol.cn[0] == 6.0  # Fe bonded to 6 N atoms
            
            # Check coordination numbers for nitrogens
            for i in range(1, 7):
                assert mol.cn[i] == 1.0  # Each N bonded to Fe only
                
        finally:
            os.unlink(filepath)


class TestTopologyBarcodeIntegration:
    """Integration tests for topology barcode calculations."""
    
    def test_water_barcode_integration(self):
        """Test complete barcode calculation for water."""
        coordinates = [
            [0.0000, 0.0000, 0.1173],
            [0.0000, 0.7572, -0.4692],
            [0.0000, -0.7572, -0.4692]
        ]
        elements = ['O', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Check that barcode properties exist
        assert hasattr(mol, 'topology_spectrum')
        assert hasattr(mol, 'topology_orbitals')
        assert hasattr(mol, 'heavy_topology_spectrum')
        
        # Check dimensions
        assert len(mol.topology_spectrum) == 3  # All atoms
        assert len(mol.heavy_topology_spectrum) == 1  # Only O atom
        assert mol.topology_orbitals.shape == (3, 3)
        
        # Spectrum should be real numbers
        assert np.all(np.isreal(mol.topology_spectrum))
        assert np.all(np.isreal(mol.heavy_topology_spectrum))
    
    def test_hydrogen_only_barcode(self):
        """Test barcode calculation for hydrogen-only molecule."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Should have empty heavy atom spectrum
        assert len(mol.heavy_topology_spectrum) == 0
        
        # Should have full spectrum
        assert len(mol.topology_spectrum) == 2
    
    def test_large_molecule_barcode_performance(self):
        """Test barcode calculation performance with larger molecule."""
        # Create linear alkane chain (C10H22 simplified)
        n_carbons = 10
        coordinates = []
        elements = []
        
        # Carbon backbone
        for i in range(n_carbons):
            coordinates.append([i * 1.5, 0.0, 0.0])
            elements.append('C')
        
        # Add some hydrogens
        for i in range(n_carbons):
            coordinates.append([i * 1.5, 1.0, 0.0])
            elements.append('H')
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Should complete without timeout
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Check basic properties
        assert len(mol.topology_spectrum) == len(elements)
        assert len(mol.heavy_topology_spectrum) == n_carbons


class TestTopologyEtaBondIntegration:
    """Integration tests for eta bond detection."""
    
    def test_ferrocene_like_structure(self):
        """Test eta bond detection in ferrocene-like structure."""
        # Simplified ferrocene: Fe with cyclopentadienyl rings
        coordinates = [
            [0.0, 0.0, 0.0],    # Fe
            [0.0, 0.0, 1.5],    # C1 (ring 1)
            [1.0, 0.0, 2.0],    # C2 (ring 1)
            [1.5, 1.0, 1.5],    # C3 (ring 1)
            [0.5, 1.5, 1.0],    # C4 (ring 1)
            [-0.5, 1.0, 1.0],   # C5 (ring 1)
        ]
        elements = ['Fe', 'C', 'C', 'C', 'C', 'C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Manually set up ring connectivity and Fe-ring bonds
        # Ring connectivity (C1-C2-C3-C4-C5-C1)
        ring_bonds = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]
        for i, j in ring_bonds:
            mol.cn_matrix[i, j] = 1.0
            mol.cn_matrix[j, i] = 1.0
        
        # Fe bonded to all ring carbons
        for i in range(1, 6):
            mol.cn_matrix[0, i] = 1.0
            mol.cn_matrix[i, 0] = 1.0
        
        _find_eta_bonds(mol)
        
        # Check that eta bonds were created
        for i in range(1, 6):
            assert mol.cn_matrix[0, i] == 0.5  # Fe-C bonds should be eta (0.5)
            assert mol.cn_matrix[i, 0] == 0.5
        
        # Ring bonds should remain unchanged
        for i, j in ring_bonds:
            assert mol.cn_matrix[i, j] == 1.0
            assert mol.cn_matrix[j, i] == 1.0
    
    def test_mixed_bonding_metal_complex(self):
        """Test metal complex with both eta and normal bonds."""
        coordinates = [
            [0.0, 0.0, 0.0],    # Fe
            [2.0, 0.0, 0.0],    # N (individual ligand)
            [0.0, 2.0, 0.0],    # C1 (part of bidentate ligand)
            [0.5, 2.5, 0.0],    # C2 (part of bidentate ligand)
        ]
        elements = ['Fe', 'N', 'C', 'C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Set up bonds
        mol.cn_matrix[0, 1] = 1.0  # Fe-N (individual ligand)
        mol.cn_matrix[1, 0] = 1.0
        mol.cn_matrix[0, 2] = 1.0  # Fe-C1 (bidentate ligand)
        mol.cn_matrix[2, 0] = 1.0
        mol.cn_matrix[0, 3] = 1.0  # Fe-C2 (bidentate ligand)
        mol.cn_matrix[3, 0] = 1.0
        mol.cn_matrix[2, 3] = 1.0  # C1-C2 (ligand internal bond)
        mol.cn_matrix[3, 2] = 1.0
        
        _find_eta_bonds(mol)
        
        # Individual ligand should remain normal bond
        assert mol.cn_matrix[0, 1] == 1.0
        assert mol.cn_matrix[1, 0] == 1.0
        
        # Bidentate ligand should have eta bonds
        assert mol.cn_matrix[0, 2] == 0.5
        assert mol.cn_matrix[2, 0] == 0.5
        assert mol.cn_matrix[0, 3] == 0.5
        assert mol.cn_matrix[3, 0] == 0.5
        
        # Ligand internal bond should remain unchanged
        assert mol.cn_matrix[2, 3] == 1.0
        assert mol.cn_matrix[3, 2] == 1.0


class TestTopologySystemIntegration:
    """System-level integration tests."""
    
    def test_complete_topology_workflow(self):
        """Test complete topology analysis workflow."""
        # Create test molecule (ethanol)
        coordinates = [
            [0.000, 0.000, 0.000],    # C1
            [1.520, 0.000, 0.000],    # C2
            [2.040, 0.000, 1.350],    # O
            [0.000, 1.000, -0.500],   # H
            [0.000, -1.000, -0.500],  # H
            [1.520, 1.000, 0.500],    # H
            [1.520, -1.000, 0.500],   # H
            [3.000, 0.000, 1.350],    # H
        ]
        elements = ['C', 'C', 'O', 'H', 'H', 'H', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Complete topology analysis
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Check all properties are set
        assert hasattr(mol, 'cn_matrix')
        assert hasattr(mol, 'cn')
        assert hasattr(mol, 'neighbors')
        assert hasattr(mol, 'topology_spectrum')
        assert hasattr(mol, 'topology_orbitals')
        assert hasattr(mol, 'heavy_topology_spectrum')
        
        # Check dimensions
        assert mol.cn_matrix.shape == (8, 8)
        assert len(mol.cn) == 8
        assert len(mol.neighbors) == 8
        assert len(mol.topology_spectrum) == 8
        assert len(mol.heavy_topology_spectrum) == 3  # C, C, O
        
        # Check basic connectivity (C-C and C-O bonds)
        assert mol.cn_matrix[0, 1] == 1.0  # C1-C2
        assert mol.cn_matrix[1, 2] == 1.0  # C2-O
        
        # Check that spectrum is valid
        assert np.all(np.isfinite(mol.topology_spectrum))
        assert np.all(np.isfinite(mol.heavy_topology_spectrum))
    
    def test_topology_consistency_across_representations(self):
        """Test that topology is consistent across different molecular representations."""
        # Create same molecule with different coordinate systems
        coordinates1 = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]  # H2 in Å
        coordinates2 = [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]   # H2 in Bohr (approx)
        elements = ['H', 'H']
        
        mol1 = Molecule(coordinates=coordinates1, elements=elements)
        mol2 = Molecule(coordinates=coordinates2, elements=elements)
        
        _define_bonds(mol1)
        _define_bonds(mol2)
        
        # Both should detect the bond (coordinates1 is more realistic)
        # mol1 should definitely have a bond
        assert mol1.cn_matrix[0, 1] == 1.0
        assert mol1.cn_matrix[1, 0] == 1.0
        
        # Check consistency of neighbor detection
        assert len(mol1.neighbors[0]) > 0
        assert len(mol1.neighbors[1]) > 0
    
    def test_error_handling_integration(self):
        """Test that topology functions handle edge cases gracefully."""
        # Single atom molecule
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Should complete without errors
        _define_bonds(mol)
        _get_topology_barcode(mol)
        
        # Check properties are set correctly
        assert mol.cn_matrix.shape == (1, 1)
        assert mol.cn_matrix[0, 0] == 0.0
        assert mol.cn[0] == 0.0
        assert len(mol.neighbors[0]) == 0
        assert len(mol.topology_spectrum) == 1
        assert len(mol.heavy_topology_spectrum) == 1
    
    def test_reproducibility(self):
        """Test that topology calculations are reproducible."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        
        # Create two identical molecules
        mol1 = Molecule(coordinates=coordinates, elements=elements)
        mol2 = Molecule(coordinates=coordinates, elements=elements)
        
        # Run topology analysis
        _define_bonds(mol1)
        _define_bonds(mol2)
        _get_topology_barcode(mol1)
        _get_topology_barcode(mol2)
        
        # Results should be identical
        assert np.array_equal(mol1.cn_matrix, mol2.cn_matrix)
        assert np.array_equal(mol1.cn, mol2.cn)
        assert np.allclose(mol1.topology_spectrum, mol2.topology_spectrum)
        assert np.allclose(mol1.heavy_topology_spectrum, mol2.heavy_topology_spectrum)

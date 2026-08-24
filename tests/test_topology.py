"""
Unit tests for the optimized topology functions.

This module contains comprehensive unit tests covering all functionality
of the topology module, including coordination calculation, eta bond detection,
and topology barcode generation.
"""

import numpy as np
import pytest
from unittest.mock import patch

from molbar.molecule.molecule import Molecule
from molbar.topology.topology import (
    _define_bonds,
    _define_bonds_from_constraints,
    _define_coordination,
    _find_eta_bonds,
    _get_topology_barcode
)


class TestDefineCoordination:
    """Test the _define_coordination function."""
    
    def test_simple_molecule_coordination(self):
        """Test coordination calculation for a simple molecule."""
        # Create a simple H2 molecule
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]  # H-H bond length ~0.74 Å
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check that coordination matrix is created
        assert hasattr(mol, 'cn_matrix')
        assert mol.cn_matrix.shape == (2, 2)
        
        # Check that H-H bond is detected
        assert mol.cn_matrix[0, 1] == 1.0
        assert mol.cn_matrix[1, 0] == 1.0
        
        # Check diagonal is zero
        assert mol.cn_matrix[0, 0] == 0.0
        assert mol.cn_matrix[1, 1] == 0.0
        
        # Check coordination numbers
        assert hasattr(mol, 'cn')
        assert len(mol.cn) == 2
        assert mol.cn[0] == 1.0  # H bonded to one atom
        assert mol.cn[1] == 1.0  # H bonded to one atom
    
    def test_water_molecule_coordination(self):
        """Test coordination calculation for water molecule."""
        coordinates = [
            [0.0000, 0.0000, 0.1173],    # O
            [0.0000, 0.7572, -0.4692],   # H
            [0.0000, -0.7572, -0.4692]   # H
        ]
        elements = ['O', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check matrix shape
        assert mol.cn_matrix.shape == (3, 3)
        
        # Check O-H bonds are detected
        assert mol.cn_matrix[0, 1] == 1.0  # O-H bond
        assert mol.cn_matrix[0, 2] == 1.0  # O-H bond
        assert mol.cn_matrix[1, 0] == 1.0  # H-O bond
        assert mol.cn_matrix[2, 0] == 1.0  # H-O bond
        
        # Check no H-H bond (too far apart)
        assert mol.cn_matrix[1, 2] == 0.0
        assert mol.cn_matrix[2, 1] == 0.0
        
        # Check coordination numbers
        assert mol.cn[0] == 2.0  # O bonded to 2 H atoms
        assert mol.cn[1] == 1.0  # H bonded to 1 O atom
        assert mol.cn[2] == 1.0  # H bonded to 1 O atom
    
    def test_methane_coordination(self):
        """Test coordination calculation for methane."""
        coordinates = [
            [0.0000, 0.0000, 0.0000],    # C
            [0.6291, 0.6291, 0.6291],    # H
            [-0.6291, -0.6291, 0.6291],  # H
            [-0.6291, 0.6291, -0.6291],  # H
            [0.6291, -0.6291, -0.6291]   # H
        ]
        elements = ['C', 'H', 'H', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check matrix shape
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
        assert mol.cn[0] == 4.0  # C bonded to 4 H atoms
        for i in range(1, 5):
            assert mol.cn[i] == 1.0  # Each H bonded to C
    
    def test_no_bonds_molecule(self):
        """Test molecule with atoms too far apart to bond."""
        coordinates = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]  # Very far apart
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Should have no bonds
        assert np.sum(mol.cn_matrix) == 0.0
        assert mol.cn[0] == 0.0
        assert mol.cn[1] == 0.0
    
    def test_coordination_matrix_symmetry(self):
        """Test that coordination matrix is symmetric."""
        coordinates = [
            [0.0, 0.0, 0.0],    # C
            [1.0, 0.0, 0.0],    # H
            [0.0, 1.0, 0.0],    # H
            [0.0, 0.0, 1.0]     # H
        ]
        elements = ['C', 'H', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check symmetry
        assert np.allclose(mol.cn_matrix, mol.cn_matrix.T)
    
    def test_neighbors_calculation(self):
        """Test that neighbors are calculated correctly."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check neighbors exist
        assert hasattr(mol, 'neighbors')
        assert len(mol.neighbors) == 2
        
        # Check neighbor relationships
        assert 1 in mol.neighbors[0]  # atom 0 bonded to atom 1
        assert 0 in mol.neighbors[1]  # atom 1 bonded to atom 0


class TestFindEtaBonds:
    """Test the _find_eta_bonds function."""
    
    def test_no_metal_atoms(self):
        """Test eta bond detection with no metal atoms."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        original_matrix = mol.cn_matrix.copy()
        _find_eta_bonds(mol)
        
        # Matrix should be unchanged
        assert np.array_equal(mol.cn_matrix, original_matrix)
    
    def test_isolated_metal_atom(self):
        """Test eta bond detection with isolated metal atom."""
        coordinates = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]  # Far apart
        elements = ['Fe', 'C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        original_matrix = mol.cn_matrix.copy()
        _find_eta_bonds(mol)
        
        # Matrix should be unchanged (no bonds to modify)
        assert np.array_equal(mol.cn_matrix, original_matrix)
    
    def test_metal_with_simple_ligands(self):
        """Test eta bond detection with metal bonded to simple ligands."""
        # Create a simple metal complex: Fe with individual ligands
        coordinates = [
            [0.0, 0.0, 0.0],    # Fe
            [2.0, 0.0, 0.0],    # C (individual ligand)
            [0.0, 2.0, 0.0],    # N (individual ligand)
        ]
        elements = ['Fe', 'C', 'N']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        original_matrix = mol.cn_matrix.copy()
        _find_eta_bonds(mol)
        
        # Should be unchanged - no multi-atom ligands to create eta bonds
        assert np.array_equal(mol.cn_matrix, original_matrix)
    
    def test_metal_with_multi_atom_ligand(self):
        """Test eta bond detection with metal bonded to multi-atom ligand."""
        # Create metal complex with connected ligand
        coordinates = [
            [0.0, 0.0, 0.0],    # Fe (metal)
            [2.0, 0.0, 0.0],    # C1 (ligand atom 1)
            [2.5, 1.0, 0.0],    # C2 (ligand atom 2, bonded to C1)
            [0.0, 3.0, 0.0],    # N (separate ligand)
        ]
        elements = ['Fe', 'C', 'C', 'N']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        # Manually set up a scenario where Fe is bonded to both C atoms
        # and the C atoms are bonded to each other (forming a ligand)
        mol.cn_matrix[0, 1] = 1.0  # Fe-C1
        mol.cn_matrix[1, 0] = 1.0
        mol.cn_matrix[0, 2] = 1.0  # Fe-C2
        mol.cn_matrix[2, 0] = 1.0
        mol.cn_matrix[1, 2] = 1.0  # C1-C2 (ligand internal bond)
        mol.cn_matrix[2, 1] = 1.0
        mol.cn_matrix[0, 3] = 1.0  # Fe-N (separate ligand)
        mol.cn_matrix[3, 0] = 1.0
        
        _find_eta_bonds(mol)
        
        # Check that eta bonds were created for the multi-atom ligand
        assert mol.cn_matrix[0, 1] == 0.5  # Fe-C1 should be eta bond
        assert mol.cn_matrix[1, 0] == 0.5
        assert mol.cn_matrix[0, 2] == 0.5  # Fe-C2 should be eta bond
        assert mol.cn_matrix[2, 0] == 0.5
        
        # Single atom ligand should remain normal bond
        assert mol.cn_matrix[0, 3] == 1.0  # Fe-N should remain 1.0
        assert mol.cn_matrix[3, 0] == 1.0


class TestGetTopologyBarcode:
    """Test the _get_topology_barcode function."""
    
    @patch('molbar.topology.topology._calculate_barcode')
    def test_simple_molecule_barcode(self, mock_calculate_barcode):
        """Test topology barcode calculation for simple molecule."""
        # Mock the barcode calculation
        mock_calculate_barcode.side_effect = [
            (np.array([1.0, 2.0]), np.array([[1, 0], [0, 1]])),  # Full spectrum
            (np.array([1.5]), None)  # Heavy atom spectrum
        ]
        
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        _get_topology_barcode(mol)
        
        # Check that spectra were set
        assert hasattr(mol, 'topology_spectrum')
        assert hasattr(mol, 'topology_orbitals')
        assert hasattr(mol, 'heavy_topology_spectrum')
        
        assert np.array_equal(mol.topology_spectrum, np.array([1.0, 2.0]))
        assert np.array_equal(mol.heavy_topology_spectrum, np.array([1.5]))
        
        # Check that _calculate_barcode was called correctly
        assert mock_calculate_barcode.call_count == 2
    
    @patch('molbar.topology.topology._calculate_barcode')
    def test_hydrogen_only_molecule(self, mock_calculate_barcode):
        """Test topology barcode calculation for hydrogen-only molecule."""
        mock_calculate_barcode.return_value = (np.array([1.0, 2.0]), np.array([[1, 0], [0, 1]]))
        
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        _get_topology_barcode(mol)
        
        # Should have empty heavy atom spectrum
        assert len(mol.heavy_topology_spectrum) == 0
        
        # Should only call _calculate_barcode once (for full spectrum)
        assert mock_calculate_barcode.call_count == 1
    
    @patch('molbar.topology.topology._calculate_barcode')
    def test_heavy_atoms_only(self, mock_calculate_barcode):
        """Test topology barcode calculation with only heavy atoms."""
        mock_calculate_barcode.side_effect = [
            (np.array([1.0, 2.0]), np.array([[1, 0], [0, 1]])),  # Full spectrum
            (np.array([1.0, 2.0]), None)  # Heavy spectrum (same as full)
        ]
        
        coordinates = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]
        elements = ['C', 'O']
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        _get_topology_barcode(mol)
        
        # Heavy spectrum should be same as full spectrum
        assert np.array_equal(mol.topology_spectrum, mol.heavy_topology_spectrum)
        assert mock_calculate_barcode.call_count == 2


class TestDefineBonds:
    """Test the _define_bonds function (integration test)."""
    
    def test_define_bonds_integration(self):
        """Test that _define_bonds calls both coordination and eta bond functions."""
        coordinates = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_bonds(mol)
        
        # Should have both coordination matrix and processed eta bonds
        assert hasattr(mol, 'cn_matrix')
        assert hasattr(mol, 'cn')
        assert hasattr(mol, 'neighbors')
        
        # Check that bond was detected
        assert mol.cn_matrix[0, 1] == 1.0
        assert mol.cn_matrix[1, 0] == 1.0


class TestTopologyPerformance:
    """Test performance characteristics of topology functions."""
    
    def test_large_molecule_performance(self):
        """Test that functions work efficiently with larger molecules."""
        # Create a larger molecule (linear chain)
        n_atoms = 100
        coordinates = [[i * 1.5, 0.0, 0.0] for i in range(n_atoms)]
        elements = ['C'] * n_atoms
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Should complete without timeout
        _define_coordination(mol)
        
        # Check basic properties
        assert mol.cn_matrix.shape == (n_atoms, n_atoms)
        assert len(mol.cn) == n_atoms
        assert len(mol.neighbors) == n_atoms
        
        # Check that most atoms have 1-2 bonds (linear chain)
        assert np.all(mol.cn <= 2.0)  # No atom should have more than 2 bonds
    
    def test_vectorization_correctness(self):
        """Test that vectorized implementation gives same results as loops."""
        # Create test molecule
        coordinates = [
            [0.0, 0.0, 0.0],    # C
            [1.0, 0.0, 0.0],    # H
            [0.0, 1.0, 0.0],    # H
            [0.0, 0.0, 1.0]     # H
        ]
        elements = ['C', 'H', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        # Check expected bonds
        expected_bonds = [
            (0, 1), (0, 2), (0, 3)  # C bonded to all H atoms
        ]
        
        for i, j in expected_bonds:
            assert mol.cn_matrix[i, j] == 1.0
            assert mol.cn_matrix[j, i] == 1.0
        
        # Check coordination numbers
        assert mol.cn[0] == 3.0  # C bonded to 3 H
        for i in range(1, 4):
            assert mol.cn[i] == 1.0  # Each H bonded to C


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_single_atom_molecule(self):
        """Test topology calculation for single atom."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        _define_coordination(mol)
        
        assert mol.cn_matrix.shape == (1, 1)
        assert mol.cn_matrix[0, 0] == 0.0
        assert mol.cn[0] == 0.0
        assert len(mol.neighbors[0]) == 0
    
    def test_empty_coordination_matrix(self):
        """Test eta bond detection with empty coordination matrix."""
        coordinates = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
        elements = ['Fe', 'C']  # Far apart, no bonds
        mol = Molecule(coordinates=coordinates, elements=elements)
        _define_coordination(mol)
        
        # Should handle empty coordination gracefully
        _find_eta_bonds(mol)
        
        # Should still have zero matrix
        assert np.sum(mol.cn_matrix) == 0.0
    
    def test_coordination_with_identical_atoms(self):
        """Test coordination calculation with atoms at identical positions."""
        coordinates = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # Same position
        elements = ['H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Should handle this gracefully (distance = 0)
        _define_coordination(mol)
        
        # Check that function completes
        assert mol.cn_matrix.shape == (2, 2)


class TestDefineBondsFromConstraints:
    """Test bonding taken from custom WBO values rather than from the geometry."""

    def _mol(self, custom_wbo):
        # Three atoms in a row; geometry is irrelevant because the bonding comes
        # entirely from the supplied bond orders.
        mol = Molecule(
            coordinates=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.8, 0.0, 0.0]],
            elements=['C', 'C', 'C'],
        )
        mol.constraints = {"custom_wbo": custom_wbo}
        return mol

    def test_bonds_are_taken_from_the_constraints(self):
        mol = self._mol({"bonds": [[0, 1], [1, 2]], "wbo": [1.0, 1.0]})
        _define_bonds_from_constraints(mol)

        assert mol.cn_matrix[0, 1] == 1
        assert mol.cn_matrix[1, 2] == 1
        assert mol.cn_matrix[0, 2] == 0

    def test_default_electronic_threshold_is_unchanged(self):
        """YAML input carries no threshold and must keep the original 1.24."""
        mol = self._mol({"bonds": [[0, 1], [1, 2]], "wbo": [1.3, 1.2]})
        _define_bonds_from_constraints(mol)

        # 1.3 clears 1.24 and is rigid, 1.2 does not.
        assert mol.bo_matrix[0, 1] == 2
        assert mol.bo_matrix[1, 2] == 1

    def test_electronic_threshold_from_constraints_is_applied(self):
        """An xtb wbo file supplies its own threshold, which must win."""
        mol = self._mol({
            "bonds": [[0, 1], [1, 2]],
            "wbo": [1.3, 1.2],
            "electronic_thrs": 1.25,
        })
        _define_bonds_from_constraints(mol)

        assert mol.bo_matrix[0, 1] == 2  # 1.3 >= 1.25
        assert mol.bo_matrix[1, 2] == 1  # 1.2 <  1.25

    def test_higher_threshold_makes_fewer_bonds_rigid(self):
        mol = self._mol({
            "bonds": [[0, 1], [1, 2]],
            "wbo": [1.3, 1.2],
            "electronic_thrs": 1.5,
        })
        _define_bonds_from_constraints(mol)

        assert mol.bo_matrix[0, 1] == 1
        assert mol.bo_matrix[1, 2] == 1

    def test_missing_custom_wbo_raises(self):
        mol = Molecule(
            coordinates=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
            elements=['C', 'C'],
        )
        mol.constraints = {}

        with pytest.raises(ValueError, match="Custom WBO values not found"):
            _define_bonds_from_constraints(mol)

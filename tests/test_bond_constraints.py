"""
Unit tests for bond constraints module.

This module contains comprehensive unit tests for the bond constraints functionality,
testing the efficient implementation of bond constraint generation.
"""

import numpy as np
import pytest
from unittest.mock import Mock
from molbar.constraints.bond_constraints import _define_bond_constraints
from molbar.molecule.molecule import Molecule
from molbar.data.config import config

rcov = np.array(config.config_data["covalent_radii"]["values"])


class TestBondConstraints:
    """Test cases for bond constraint generation."""

    @pytest.fixture
    def simple_molecule(self):
        """Create a simple molecule with basic connectivity."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 1, 1, 1])
        mol.bond_constraints = []
        return mol

    @pytest.fixture
    def linear_molecule(self):
        """Create a linear molecule (e.g., CO2-like)."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 8, 6])  # C, O, C
        mol.bond_constraints = []
        return mol

    @pytest.fixture
    def triangular_molecule(self):
        """Create a triangular molecule."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 6, 6])  # All carbons
        mol.bond_constraints = []
        return mol

    @pytest.fixture
    def isolated_atoms(self):
        """Create molecule with isolated atoms (no bonds)."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([1, 1, 1])  # All hydrogens
        mol.bond_constraints = []
        return mol

    def test_define_bond_constraints_simple_molecule(self, simple_molecule):
        """Test bond constraint generation for a simple molecule."""
        _define_bond_constraints(simple_molecule)
        
        # Should have 3 bonds: (0,1), (0,2), (1,3)
        assert len(simple_molecule.bond_constraints) == 3
        
        # Check constraint structure
        for constraint in simple_molecule.bond_constraints:
            assert "nodes" in constraint
            assert "distance" in constraint
            assert isinstance(constraint["nodes"], np.ndarray)
            assert len(constraint["nodes"]) == 2
            assert constraint["distance"] > 0
        
        # Check specific constraints
        bonds = [tuple(sorted(c["nodes"])) for c in simple_molecule.bond_constraints]
        expected_bonds = [(0, 1), (0, 2), (1, 3)]
        assert set(bonds) == set(expected_bonds)
        
        # Check distances
        for constraint in simple_molecule.bond_constraints:
            i, j = constraint["nodes"]
            expected_distance = rcov[simple_molecule.atomic_numbers[i]-1] + rcov[simple_molecule.atomic_numbers[j]-1]
            assert constraint["distance"] == expected_distance

    def test_define_bond_constraints_linear_molecule(self, linear_molecule):
        """Test bond constraint generation for a linear molecule."""
        _define_bond_constraints(linear_molecule)
        
        # Should have 2 bonds: (0,1), (1,2)
        assert len(linear_molecule.bond_constraints) == 2
        
        bonds = [tuple(sorted(c["nodes"])) for c in linear_molecule.bond_constraints]
        expected_bonds = [(0, 1), (1, 2)]
        assert set(bonds) == set(expected_bonds)
        
        # Check distances are correct
        for constraint in linear_molecule.bond_constraints:
            i, j = constraint["nodes"]
            expected_distance = rcov[linear_molecule.atomic_numbers[i]-1] + rcov[linear_molecule.atomic_numbers[j]-1]
            assert constraint["distance"] == expected_distance

    def test_define_bond_constraints_triangular_molecule(self, triangular_molecule):
        """Test bond constraint generation for a triangular molecule."""
        _define_bond_constraints(triangular_molecule)
        
        # Should have 3 bonds: (0,1), (0,2), (1,2)
        assert len(triangular_molecule.bond_constraints) == 3
        
        bonds = [tuple(sorted(c["nodes"])) for c in triangular_molecule.bond_constraints]
        expected_bonds = [(0, 1), (0, 2), (1, 2)]
        assert set(bonds) == set(expected_bonds)
        
        # All distances should be the same (1.5) since all atoms have same rcov
        for constraint in triangular_molecule.bond_constraints:
            assert constraint["distance"] == 1.5

    def test_define_bond_constraints_isolated_atoms(self, isolated_atoms):
        """Test bond constraint generation with no bonds."""
        _define_bond_constraints(isolated_atoms)
        
        # Should have no bond constraints
        assert len(isolated_atoms.bond_constraints) == 0

    def test_define_bond_constraints_empty_molecule(self):
        """Test bond constraint generation with empty molecule."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([]).reshape(0, 0)
        mol.atomic_numbers = np.array([])
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should handle empty case gracefully
        assert len(mol.bond_constraints) == 0

    def test_define_bond_constraints_single_atom(self):
        """Test bond constraint generation with single atom."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([[0]], dtype=float)
        mol.atomic_numbers = np.array([6])  # Single carbon
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should have no bonds
        assert len(mol.bond_constraints) == 0

    def test_define_bond_constraints_preserves_existing(self, simple_molecule):
        """Test that function extends rather than replaces existing constraints."""
        # Add some existing constraints
        existing_constraint = {
            "nodes": np.array([10, 11]),
            "distance": 999.0
        }
        simple_molecule.bond_constraints = [existing_constraint]
        
        _define_bond_constraints(simple_molecule)
        
        # Should have existing + new constraints
        assert len(simple_molecule.bond_constraints) == 4  # 1 existing + 3 new
        
        # Check that existing constraint is preserved
        assert existing_constraint in simple_molecule.bond_constraints

    def test_define_bond_constraints_node_ordering(self, simple_molecule):
        """Test that nodes are ordered correctly (i < j)."""
        _define_bond_constraints(simple_molecule)
        
        for constraint in simple_molecule.bond_constraints:
            nodes = constraint["nodes"]
            assert nodes[0] < nodes[1], f"Nodes should be ordered: {nodes}"

    def test_define_bond_constraints_different_radii(self):
        """Test with different covalent radii combinations."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([1, 6, 8])  # H, C, O
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        assert len(mol.bond_constraints) == 2
        
        # Check distances
        constraint_map = {tuple(c["nodes"]): c["distance"] for c in mol.bond_constraints}
        assert constraint_map[(0, 1)] == 1.07  # 0.32 + 0.75
        assert constraint_map[(0, 2)] == 0.95

    def test_define_bond_constraints_matrix_symmetry(self):
        """Test that function works correctly with upper triangular processing."""
        mol = Mock(spec=Molecule)
        # Upper triangle has connections at (0,1) and (1,2)
        mol.cn_matrix = np.array([
            [0, 1, 0],
            [0, 0, 1],  # This creates bonds (0,1) and (1,2) in upper triangle
            [0, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 6, 6])  # All carbons
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should find 2 bonds from upper triangle: (0,1) and (1,2)
        assert len(mol.bond_constraints) == 2
        bonds = [tuple(c["nodes"]) for c in mol.bond_constraints]
        assert (0, 1) in bonds
        assert (1, 2) in bonds

    def test_define_bond_constraints_large_molecule_performance(self):
        """Test performance with larger molecule."""
        n_atoms = 100
        mol = Mock(spec=Molecule)
        
        # Create sparse connectivity (each atom connected to next 2)
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        for i in range(n_atoms - 2):
            mol.cn_matrix[i, i + 1] = 1
            mol.cn_matrix[i + 1, i] = 1
            mol.cn_matrix[i, i + 2] = 1
            mol.cn_matrix[i + 2, i] = 1
        
        mol.atomic_numbers = np.array([6] * n_atoms)  # All carbons
        mol.bond_constraints = []
        
        import time
        start_time = time.time()
        _define_bond_constraints(mol)
        end_time = time.time()
        
        # Should complete quickly (< 0.1 seconds)
        assert end_time - start_time < 0.1
        
        # Check correctness - count bonds from upper triangle of connectivity matrix
        expected_bonds = np.sum(np.triu(mol.cn_matrix, k=1) > 0)
        assert len(mol.bond_constraints) == expected_bonds

    def test_define_bond_constraints_floating_point_matrix(self):
        """Test with floating point connectivity matrix values."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0.0, 1.5, 0.8],
            [1.5, 0.0, 2.0],
            [0.8, 2.0, 0.0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 6, 6])  # All carbons
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should detect all non-zero connections in upper triangle
        assert len(mol.bond_constraints) == 3
        
        bonds = [tuple(sorted(c["nodes"])) for c in mol.bond_constraints]
        expected_bonds = [(0, 1), (0, 2), (1, 2)]
        assert set(bonds) == set(expected_bonds)


class TestBondConstraintsEdgeCases:
    """Test edge cases and error conditions."""

    @pytest.fixture
    def simple_molecule(self):
        """Create a simple molecule with basic connectivity."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 1, 1, 1])
        mol.bond_constraints = []
        return mol

    def test_memory_efficiency(self):
        """Test memory efficiency with large sparse matrix."""
        n_atoms = 1000
        mol = Mock(spec=Molecule)
        
        # Very sparse connectivity (only first and last atoms connected)
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        mol.cn_matrix[0, n_atoms-1] = 1
        mol.cn_matrix[n_atoms-1, 0] = 1
        
        mol.atomic_numbers = np.array([6] * n_atoms)  # All carbons
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should only find one bond
        assert len(mol.bond_constraints) == 1
        assert tuple(mol.bond_constraints[0]["nodes"]) == (0, n_atoms-1)

    def test_constraint_data_types(self, simple_molecule):
        """Test that constraint data types are correct."""
        _define_bond_constraints(simple_molecule)
        
        for constraint in simple_molecule.bond_constraints:
            # Nodes should be numpy array of integers
            assert isinstance(constraint["nodes"], np.ndarray)
            assert constraint["nodes"].dtype in [np.int32, np.int64]
            
            # Distance should be float
            assert isinstance(constraint["distance"], (float, np.floating))
            
            # Should have exactly these keys
            assert set(constraint.keys()) == {"nodes", "distance"}


class TestBondConstraintsIntegration:
    """Test integration with realistic molecular scenarios."""

    def test_methane_like_molecule(self):
        """Test with methane-like tetrahedral molecule."""
        mol = Mock(spec=Molecule)
        # Central carbon connected to 4 hydrogens
        mol.cn_matrix = np.array([
            [0, 1, 1, 1, 1],  # C connected to 4 H
            [1, 0, 0, 0, 0],  # H
            [1, 0, 0, 0, 0],  # H
            [1, 0, 0, 0, 0],  # H
            [1, 0, 0, 0, 0]   # H
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 1, 1, 1, 1])  # C, H, H, H, H
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        assert len(mol.bond_constraints) == 4  # 4 C-H bonds
        
        # All bonds should be C-H with same distance
        for constraint in mol.bond_constraints:
            assert constraint["distance"] == 1.07  # 0.75 + 0.32
            # One atom should be carbon (index 0)
            assert 0 in constraint["nodes"]

    def test_water_like_molecule(self):
        """Test with water-like bent molecule."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1],  # O connected to 2 H
            [1, 0, 0],  # H
            [1, 0, 0]   # H
        ], dtype=float)
        mol.atomic_numbers = np.array([8, 1, 1])  # O, H, H
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        assert len(mol.bond_constraints) == 2  # 2 O-H bonds
        
        # All bonds should be O-H
        for constraint in mol.bond_constraints:
            assert abs(constraint["distance"] - 0.95) < 1e-10  
            assert 0 in constraint["nodes"]  # Oxygen is central

    def test_ethane_like_molecule(self):
        """Test with ethane-like molecule (C-C + C-H bonds)."""
        mol = Mock(spec=Molecule)
        # C-C bond plus C-H bonds
        mol.cn_matrix = np.array([
            [0, 1, 1, 1, 1, 0, 0, 0],  # C1
            [1, 0, 0, 0, 0, 1, 1, 1],  # C2
            [1, 0, 0, 0, 0, 0, 0, 0],  # H
            [1, 0, 0, 0, 0, 0, 0, 0],  # H
            [1, 0, 0, 0, 0, 0, 0, 0],  # H
            [0, 1, 0, 0, 0, 0, 0, 0],  # H
            [0, 1, 0, 0, 0, 0, 0, 0],  # H
            [0, 1, 0, 0, 0, 0, 0, 0]   # H
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 6, 1, 1, 1, 1, 1, 1])  # C, C, H, H, H, H, H, H
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        assert len(mol.bond_constraints) == 7  # 1 C-C + 6 C-H
        
        # Check for C-C bond and C-H bonds
        cc_bonds = [c for c in mol.bond_constraints if c["distance"] == 1.5]  # C-C
        ch_bonds = [c for c in mol.bond_constraints if c["distance"] == 1.07]  # C-H
        
        assert len(cc_bonds) == 1
        assert len(ch_bonds) == 6

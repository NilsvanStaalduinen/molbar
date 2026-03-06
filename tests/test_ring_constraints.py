"""
Unit tests for ring constraints module.

This module contains comprehensive unit tests for the ring constraints functionality,
testing the efficient implementation of dihedral constraint generation for rings.
"""

import numpy as np
import pytest
from unittest.mock import Mock
from molbar.constraints.ring_constraints import _get_ring_constraint, _define_ring_constraints
from molbar.molecule.molecule import Molecule


class TestGetRingConstraint:
    """Test cases for _get_ring_constraint function."""

    @pytest.fixture
    def mock_molecule(self):
        """Create a mock molecule with bond order matrix."""
        mol = Mock(spec=Molecule)
        # Create a 6x6 bond order matrix with mostly single bonds
        mol.bo_matrix = np.ones((6, 6)) * 0.8  # Single bonds
        np.fill_diagonal(mol.bo_matrix, 0)  # No self-bonds
        return mol

    @pytest.fixture
    def square_ring(self):
        """Create a square ring (4 atoms)."""
        return np.array([0, 1, 2, 3])

    @pytest.fixture
    def pentagonal_ring(self):
        """Create a pentagonal ring (5 atoms)."""
        return np.array([0, 1, 2, 3, 4])

    @pytest.fixture
    def hexagonal_ring(self):
        """Create a hexagonal ring (6 atoms)."""
        return np.array([0, 1, 2, 3, 4, 5])

    def test_get_ring_constraint_square_ring(self, mock_molecule, square_ring):
        """Test dihedral constraints for a 4-membered ring."""
        constraints = _get_ring_constraint(mock_molecule, square_ring)
        
        # Should have 4 dihedral constraints (one per atom)
        assert len(constraints) == 4
        
        # Check structure of constraints
        for constraint in constraints:
            assert "nodes" in constraint
            assert "dihedral" in constraint
            assert len(constraint["nodes"]) == 4
            assert constraint["dihedral"] == 0.0
            assert isinstance(constraint["nodes"], np.ndarray)
        
        # Check specific constraint sequences
        expected_sequences = [
            [3, 0, 1, 2],  # atom1=3, atom2=0, atom3=1, atom4=2
            [0, 1, 2, 3],  # atom1=0, atom2=1, atom3=2, atom4=3
            [1, 2, 3, 0],  # atom1=1, atom2=2, atom3=3, atom4=0
            [2, 3, 0, 1]   # atom1=2, atom2=3, atom3=0, atom4=1
        ]
        
        actual_sequences = [list(c["nodes"]) for c in constraints]
        assert actual_sequences == expected_sequences

    def test_get_ring_constraint_pentagonal_ring(self, mock_molecule, pentagonal_ring):
        """Test dihedral constraints for a 5-membered ring."""
        constraints = _get_ring_constraint(mock_molecule, pentagonal_ring)
        
        # Should have 5 dihedral constraints
        assert len(constraints) == 5
        
        # Check all constraints have correct structure
        for constraint in constraints:
            assert len(constraint["nodes"]) == 4
            assert constraint["dihedral"] == 0.0
            # All atoms should be from the ring
            assert all(atom in pentagonal_ring for atom in constraint["nodes"])

    def test_get_ring_constraint_hexagonal_ring(self, mock_molecule, hexagonal_ring):
        """Test dihedral constraints for a 6-membered ring."""
        constraints = _get_ring_constraint(mock_molecule, hexagonal_ring)
        
        # Should have 6 dihedral constraints
        assert len(constraints) == 6
        
        # Verify constraint sequences for hexagonal ring
        expected_first_constraint = [5, 0, 1, 2]  # atom1=5, atom2=0, atom3=1, atom4=2
        assert list(constraints[0]["nodes"]) == expected_first_constraint

    def test_get_ring_constraint_with_double_bonds(self, square_ring):
        """Test that constraints are skipped for double/triple bonds."""
        mol = Mock(spec=Molecule)
        # Create bond order matrix with one double bond
        mol.bo_matrix = np.ones((4, 4)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        
        # Make bond between atoms 1 and 2 a double bond
        mol.bo_matrix[1, 2] = 1.5
        mol.bo_matrix[2, 1] = 1.5
        
        constraints = _get_ring_constraint(mol, square_ring)
        
        # Should have 3 constraints (one skipped due to double bond)
        assert len(constraints) == 3
        
        # Check that the constraint involving the double bond is skipped
        constraint_pairs = []
        for constraint in constraints:
            nodes = constraint["nodes"]
            constraint_pairs.append((nodes[1], nodes[2]))  # atom2, atom3 pairs
        
        # Should not contain the double bond pair (1, 2)
        assert (1, 2) not in constraint_pairs

    def test_get_ring_constraint_triangular_ring(self, mock_molecule):
        """Test that triangular rings return no constraints."""
        triangular_ring = np.array([0, 1, 2])
        constraints = _get_ring_constraint(mock_molecule, triangular_ring)
        
        # Triangular rings should return empty list
        assert len(constraints) == 0

    def test_get_ring_constraint_empty_ring(self, mock_molecule):
        """Test behavior with empty ring."""
        empty_ring = np.array([])
        constraints = _get_ring_constraint(mock_molecule, empty_ring)
        
        # Empty rings should return empty list
        assert len(constraints) == 0

    def test_get_ring_constraint_single_atom_ring(self, mock_molecule):
        """Test behavior with single atom 'ring'."""
        single_atom_ring = np.array([0])
        constraints = _get_ring_constraint(mock_molecule, single_atom_ring)
        
        # Single atom rings should return empty list
        assert len(constraints) == 0

    def test_get_ring_constraint_all_double_bonds(self, square_ring):
        """Test ring where all bonds are double bonds."""
        mol = Mock(spec=Molecule)
        # All bonds are double bonds
        mol.bo_matrix = np.ones((4, 4)) * 2.0
        np.fill_diagonal(mol.bo_matrix, 0)
        
        constraints = _get_ring_constraint(mol, square_ring)
        
        # Should have no constraints (all skipped due to double bonds)
        assert len(constraints) == 0

    def test_get_ring_constraint_mixed_bond_orders(self, hexagonal_ring):
        """Test ring with mixed bond orders (aromatic-like)."""
        mol = Mock(spec=Molecule)
        mol.bo_matrix = np.ones((6, 6)) * 1.0
        np.fill_diagonal(mol.bo_matrix, 0)
        
        # Make alternating bonds higher order (aromatic-like)
        mol.bo_matrix[0, 1] = 1.3
        mol.bo_matrix[1, 0] = 1.3
        mol.bo_matrix[2, 3] = 1.3
        mol.bo_matrix[3, 2] = 1.3
        mol.bo_matrix[4, 5] = 1.3
        mol.bo_matrix[5, 4] = 1.3
        
        constraints = _get_ring_constraint(mol, hexagonal_ring)
        
        # Should have 6 constraints (1.3 < 1.15 is False, so all skipped?)
        # Actually, 1.3 > 1.15, so some should be skipped
        assert len(constraints) == 3  # Half of the constraints skipped

    def test_get_ring_constraint_large_ring(self, mock_molecule):
        """Test with a large ring (10 atoms)."""
        large_ring = np.array(range(10))
        
        # Expand bond order matrix
        mock_molecule.bo_matrix = np.ones((10, 10)) * 0.8
        np.fill_diagonal(mock_molecule.bo_matrix, 0)
        
        constraints = _get_ring_constraint(mock_molecule, large_ring)
        
        # Should have 10 constraints
        assert len(constraints) == 10
        
        # Check that all atoms appear in constraints
        all_atoms = set()
        for constraint in constraints:
            all_atoms.update(constraint["nodes"])
        assert all_atoms == set(range(10))

    def test_get_ring_constraint_node_ordering(self, mock_molecule, square_ring):
        """Test that nodes are in correct sequential order."""
        constraints = _get_ring_constraint(mock_molecule, square_ring)
        
        for i, constraint in enumerate(constraints):
            nodes = constraint["nodes"]
            # atom2 should be ring[i]
            assert nodes[1] == square_ring[i]
            # atom3 should be ring[(i+1) % len(ring)]
            assert nodes[2] == square_ring[(i + 1) % len(square_ring)]

    def test_get_ring_constraint_data_types(self, mock_molecule, square_ring):
        """Test that returned data has correct types."""
        constraints = _get_ring_constraint(mock_molecule, square_ring)
        
        for constraint in constraints:
            # Nodes should be numpy array
            assert isinstance(constraint["nodes"], np.ndarray)
            # Dihedral should be float
            assert isinstance(constraint["dihedral"], float)
            # Should have exactly these keys
            assert set(constraint.keys()) == {"nodes", "dihedral"}


class TestDefineRingConstraints:
    """Test cases for _define_ring_constraints function."""

    @pytest.fixture
    def mock_molecule_with_rings(self):
        """Create a mock molecule with rings and bond order matrix."""
        mol = Mock(spec=Molecule)
        
        # Create multiple rings
        mol.rings = [
            np.array([0, 1, 2]),      # Triangle (should be skipped)
            np.array([3, 4, 5, 6]),   # Square
            np.array([7, 8, 9, 10, 11])  # Pentagon
        ]
        mol.ring_sizes = [3, 4, 5]
        
        # Create bond order matrix
        mol.bo_matrix = np.ones((12, 12)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        
        mol.dihedral_constraints = []
        
        return mol

    def test_define_ring_constraints_basic(self, mock_molecule_with_rings):
        """Test basic ring constraint definition."""
        _define_ring_constraints(mock_molecule_with_rings)
        
        # Should have constraints from square (4) and pentagon (5)
        # Triangle should be skipped
        expected_constraints = 4 + 5  # 9 total
        assert len(mock_molecule_with_rings.dihedral_constraints) == expected_constraints
        
        # Check that all constraints have correct structure
        for constraint in mock_molecule_with_rings.dihedral_constraints:
            assert "nodes" in constraint
            assert "dihedral" in constraint
            assert len(constraint["nodes"]) == 4
            assert constraint["dihedral"] == 0.0

    def test_define_ring_constraints_no_rings(self):
        """Test behavior when molecule has no rings."""
        mol = Mock(spec=Molecule)
        mol.rings = []
        mol.ring_sizes = []
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should have no constraints
        assert len(mol.dihedral_constraints) == 0

    def test_define_ring_constraints_missing_rings_attribute(self):
        """Test behavior when molecule has no rings attribute."""
        mol = Mock(spec=Molecule)
        # No rings attribute
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should handle gracefully with no constraints
        assert len(mol.dihedral_constraints) == 0

    def test_define_ring_constraints_missing_ring_sizes(self):
        """Test behavior when ring_sizes is missing."""
        mol = Mock(spec=Molecule)
        mol.rings = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7, 8])]
        # No ring_sizes attribute
        mol.bo_matrix = np.ones((9, 9)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should calculate ring sizes and create constraints
        expected_constraints = 4 + 5  # 9 total
        assert len(mol.dihedral_constraints) == expected_constraints

    def test_define_ring_constraints_missing_dihedral_constraints(self):
        """Test behavior when dihedral_constraints attribute is missing."""
        mol = Mock(spec=Molecule)
        mol.rings = [np.array([0, 1, 2, 3])]
        mol.ring_sizes = [4]
        mol.bo_matrix = np.ones((4, 4)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        # No dihedral_constraints attribute
        
        _define_ring_constraints(mol)
        
        # Should create attribute and add constraints
        assert hasattr(mol, 'dihedral_constraints')
        assert len(mol.dihedral_constraints) == 4

    def test_define_ring_constraints_only_small_rings(self):
        """Test with only small rings (≤3 atoms)."""
        mol = Mock(spec=Molecule)
        mol.rings = [
            np.array([0, 1, 2]),      # Triangle
            np.array([3, 4]),         # Edge (shouldn't exist but test anyway)
            np.array([5])             # Single atom
        ]
        mol.ring_sizes = [3, 2, 1]
        mol.bo_matrix = np.ones((6, 6)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should have no constraints (all rings too small)
        assert len(mol.dihedral_constraints) == 0

    def test_define_ring_constraints_preserves_existing(self):
        """Test that existing constraints are preserved."""
        mol = Mock(spec=Molecule)
        mol.rings = [np.array([0, 1, 2, 3])]
        mol.ring_sizes = [4]
        mol.bo_matrix = np.ones((4, 4)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        
        # Add existing constraint
        existing_constraint = {
            "nodes": np.array([10, 11, 12, 13]),
            "dihedral": 90.0
        }
        mol.dihedral_constraints = [existing_constraint]
        
        _define_ring_constraints(mol)
        
        # Should have existing + new constraints
        assert len(mol.dihedral_constraints) == 5  # 1 existing + 4 new
        
        # Check that existing constraint is preserved
        assert existing_constraint in mol.dihedral_constraints

    def test_define_ring_constraints_with_double_bonds(self):
        """Test constraint generation with double bonds in rings."""
        mol = Mock(spec=Molecule)
        mol.rings = [np.array([0, 1, 2, 3, 4, 5])]  # Hexagon
        mol.ring_sizes = [6]
        mol.dihedral_constraints = []
        
        # Create bond order matrix with alternating double bonds
        mol.bo_matrix = np.ones((6, 6)) * 1.0
        np.fill_diagonal(mol.bo_matrix, 0)
        
        # Make some bonds double bonds (> 1.15)
        mol.bo_matrix[0, 1] = 1.5  # Double bond
        mol.bo_matrix[1, 0] = 1.5
        mol.bo_matrix[2, 3] = 1.5  # Double bond
        mol.bo_matrix[3, 2] = 1.5
        mol.bo_matrix[4, 5] = 1.5  # Double bond
        mol.bo_matrix[5, 4] = 1.5
        
        _define_ring_constraints(mol)
        
        # Should have 3 constraints (3 skipped due to double bonds)
        assert len(mol.dihedral_constraints) == 3

    def test_define_ring_constraints_multiple_ring_types(self):
        """Test with various ring sizes."""
        mol = Mock(spec=Molecule)
        mol.rings = [
            np.array([0, 1, 2, 3]),           # 4-ring
            np.array([4, 5, 6, 7, 8]),        # 5-ring
            np.array([9, 10, 11, 12, 13, 14]), # 6-ring
            np.array(range(15, 23))           # 8-ring
        ]
        mol.ring_sizes = [4, 5, 6, 8]
        mol.bo_matrix = np.ones((23, 23)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should have constraints from all rings
        expected_constraints = 4 + 5 + 6 + 8  # 23 total
        assert len(mol.dihedral_constraints) == expected_constraints

    def test_define_ring_constraints_performance_large_system(self):
        """Test performance with many rings."""
        mol = Mock(spec=Molecule)
        
        # Create 20 hexagonal rings
        n_rings = 20
        ring_size = 6
        mol.rings = []
        mol.ring_sizes = []
        
        for i in range(n_rings):
            start_atom = i * ring_size
            ring = np.array(range(start_atom, start_atom + ring_size))
            mol.rings.append(ring)
            mol.ring_sizes.append(ring_size)
        
        total_atoms = n_rings * ring_size
        mol.bo_matrix = np.ones((total_atoms, total_atoms)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        mol.dihedral_constraints = []
        
        import time
        start_time = time.time()
        _define_ring_constraints(mol)
        end_time = time.time()
        
        # Should complete in reasonable time (< 0.1 seconds)
        assert end_time - start_time < 0.1
        
        # Should have correct number of constraints
        expected_constraints = n_rings * ring_size
        assert len(mol.dihedral_constraints) == expected_constraints

    def test_define_ring_constraints_consistency(self):
        """Test that function produces consistent results across multiple runs."""
        mol = Mock(spec=Molecule)
        mol.rings = [np.array([0, 1, 2, 3, 4])]
        mol.ring_sizes = [5]
        mol.bo_matrix = np.ones((5, 5)) * 0.8
        np.fill_diagonal(mol.bo_matrix, 0)
        
        results = []
        for run in range(3):
            mol.dihedral_constraints = []
            _define_ring_constraints(mol)
            
            # Store sorted constraint data for comparison
            constraint_data = []
            for c in mol.dihedral_constraints:
                constraint_data.append((tuple(c["nodes"]), c["dihedral"]))
            constraint_data.sort()
            results.append(constraint_data)
        
        # All runs should produce identical results
        for i in range(1, len(results)):
            assert results[0] == results[i]

    def test_define_ring_constraints_atom_indices_valid(self, mock_molecule_with_rings):
        """Test that all atom indices in constraints are valid."""
        _define_ring_constraints(mock_molecule_with_rings)
        
        # Get all atoms from rings
        all_ring_atoms = set()
        for ring in mock_molecule_with_rings.rings:
            all_ring_atoms.update(ring)
        
        # Check that all constraint atoms are from rings
        for constraint in mock_molecule_with_rings.dihedral_constraints:
            for atom in constraint["nodes"]:
                assert atom in all_ring_atoms

    def test_define_ring_constraints_empty_rings_list(self):
        """Test with empty rings list but existing attribute."""
        mol = Mock(spec=Molecule)
        mol.rings = []  # Empty but existing
        mol.ring_sizes = []
        mol.dihedral_constraints = []
        
        _define_ring_constraints(mol)
        
        # Should handle empty rings gracefully
        assert len(mol.dihedral_constraints) == 0

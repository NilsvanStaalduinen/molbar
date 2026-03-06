"""
Unit and integration tests for the steric hindrance analysis module.

This module contains comprehensive tests for steric hindrance detection,
fragment merging, and atropisomeric structure analysis.
"""

import numpy as np
import pytest
from unittest.mock import Mock, patch
from scipy.spatial.transform import Rotation as R

from molbar.topography.steric_hinderance import (
    _analyze_hindered_single_bonds,
    _find_candidate_single_bonds,
    _filter_single_bonds_by_geometry,
    _analyze_steric_hindrance_for_bonds,
    _is_bond_sterically_hindered,
    _find_fragments_for_bond,
    _create_rotation_trajectory,
    merge_fragments,
    align_fragment,
    combine_fragments,
    find_neighbors,
    _idealize_atropisomer,
    _calculate_coulomb_matrix
)


class TestFindCandidateSingleBonds:
    """Test identification of candidate single bonds."""
    
    def test_find_candidate_single_bonds_basic(self):
        """Test finding single bonds that are not rigid."""
        mol = Mock()
        mol.rigidity_matrix = np.array([
            [0, 0, 1],  # Bond (0,2) is rigid
            [0, 0, 0],
            [1, 0, 0]
        ])
        mol.cn_matrix = np.array([
            [0, 1, 1],  # Bonds (0,1) and (0,2) exist
            [1, 0, 1],  # Bond (1,2) exists
            [1, 1, 0]
        ])
        
        bonds = _find_candidate_single_bonds(mol)
        
        # Should find (0,1) and (1,2) but not (0,2) since it's rigid
        expected = [(0, 1), (1, 2)]
        assert bonds == expected
    
    def test_find_candidate_single_bonds_empty(self):
        """Test with no candidate bonds."""
        mol = Mock()
        mol.rigidity_matrix = np.array([
            [0, 1, 1],  # All bonds are rigid
            [1, 0, 1],
            [1, 1, 0]
        ])
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ])
        
        bonds = _find_candidate_single_bonds(mol)
        assert bonds == []
    
    def test_find_candidate_single_bonds_no_bonds(self):
        """Test with isolated atoms (no bonds)."""
        mol = Mock()
        mol.rigidity_matrix = np.zeros((3, 3))
        mol.cn_matrix = np.zeros((3, 3))
        
        bonds = _find_candidate_single_bonds(mol)
        assert bonds == []


class TestFilterSingleBondsByGeometry:
    """Test filtering bonds by geometric criteria."""
    
    def test_filter_bonds_valid_geometry(self):
        """Test filtering with valid trigonal planar geometry."""
        mol = Mock()
        mol.cn = np.array([3, 3, 3])  # Coordination numbers (must be 3)
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "trigonal_planar"]
        mol.atomic_numbers = np.array([6, 6, 6])  # Carbon atoms (not nitrogen)
        mol.ring_atoms = set()  # No atoms in rings
        # Mock connectivity matrix where atoms are not connected (path doesn't exist)
        mol.cn_matrix = np.array([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ])
        
        bonds = [(0, 1), (1, 2)]
        filtered = _filter_single_bonds_by_geometry(bonds, mol)
        
        assert filtered == [(0, 1), (1, 2)]
    
    def test_filter_bonds_invalid_geometry(self):
        """Test filtering with non-trigonal planar geometry."""
        mol = Mock()
        mol.cn = np.array([3, 3, 3])  # Coordination numbers
        mol.geometry_classes = ["linear", "trigonal_planar", "tetrahedral"]
        
        bonds = [(0, 1), (1, 2)]
        filtered = _filter_single_bonds_by_geometry(bonds, mol)
        
        assert filtered == []  # No bonds pass geometry filter
    
    def test_filter_bonds_low_coordination(self):
        """Test filtering with low coordination numbers."""
        mol = Mock()
        mol.cn = np.array([1, 2, 1])  # Low coordination
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "trigonal_planar"]
        
        bonds = [(0, 1), (1, 2)]
        filtered = _filter_single_bonds_by_geometry(bonds, mol)
        
        assert filtered == []  # Coordination too low
    
    def test_filter_bonds_mixed_criteria(self):
        """Test filtering with mixed valid/invalid bonds."""
        mol = Mock()
        mol.cn = np.array([3, 3, 3, 3])  # All coordination 3
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "linear", "trigonal_planar"]
        mol.atomic_numbers = np.array([6, 6, 6, 6])  # Carbon atoms (not nitrogen)
        mol.ring_atoms = set()  # No atoms in rings
        # Mock connectivity matrix where atoms are not connected
        mol.cn_matrix = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])
        
        bonds = [(0, 1), (1, 2), (2, 3)]
        filtered = _filter_single_bonds_by_geometry(bonds, mol)
        
        assert filtered == [(0, 1)]  # Only first bond passes all criteria (geometry)


class TestStericHindranceAnalysis:
    """Test steric hindrance prediction and analysis."""
    
    @patch('molbar.topography.steric_hinderance.config')
    def test_is_bond_sterically_hindered_true(self, mock_config):
        """Test bond that is predicted to be sterically hindered."""
        mol = Mock()
        bond = (0, 1)
        
        # Mock successful trajectory generation
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.return_value = (np.random.randn(360, 10, 3), np.array([6, 6, 1, 1, 1, 1, 1, 1, 1, 1]), np.zeros((4,4)))
            
            # Mock model prediction
            mock_config.steric_model.predict.return_value = (True, 1.0)
            
            result = _is_bond_sterically_hindered(mol, bond)
            
            assert result[0] is True
            mock_config.steric_model.predict.assert_called_once()
    
    @patch('molbar.topography.steric_hinderance.config')
    def test_is_bond_sterically_hindered_false(self, mock_config):
        """Test bond that is not sterically hindered."""
        mol = Mock()
        bond = (0, 1)
        
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.return_value = (np.random.randn(360, 10, 3), np.array([6, 6, 1, 1, 1, 1, 1, 1, 1, 1]),np.zeros((4,4)))
            mock_config.steric_model.predict.return_value = (False, 0.0)
            
            result = _is_bond_sterically_hindered(mol, bond)
            
            assert result[0] is False
    
    def test_is_bond_sterically_hindered_trajectory_fails(self):
        """Test handling when trajectory generation fails."""
        mol = Mock()
        bond = (0, 1)
        
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.return_value = (None, None, None)
            
            result = _is_bond_sterically_hindered(mol, bond)
            
            assert result is False
    
    def test_analyze_steric_hindrance_for_bonds(self):
        """Test analysis of multiple bonds."""
        mol = Mock()
        bonds = [(0, 1), (1, 2), (2, 3)]
        
        with patch('molbar.topography.steric_hinderance._is_bond_sterically_hindered') as mock_hindered:
            # First and third bonds are hindered
            mock_hindered.side_effect = [(True, 0.9), (False, 0.1), (True, 0.8)]
            
            result = _analyze_steric_hindrance_for_bonds(mol, bonds)
            assert result[0] == [(0, 1), (2, 3)]
            assert mock_hindered.call_count == 3


class TestTrajectoryGeneration:
    """Test rotation trajectory generation."""
    
    def test_create_rotation_trajectory(self):
        """Test creation of 360-degree rotation trajectory."""
        coordinates = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [3, 1, 0]  # This part will be rotated
        ])
        cut_index = 2  # Rotate atoms after index 2
        
        trajectory = _create_rotation_trajectory(coordinates, cut_index)
        
        # Check trajectory shape
        assert trajectory.shape == (360, 4, 3)
        
        # Check that first two atoms don't move (all frames should have same coordinates)
        for frame in trajectory:
            np.testing.assert_array_equal(frame[0], coordinates[0])
            np.testing.assert_array_equal(frame[1], coordinates[1])
        
        # Check that last atoms are rotated
        assert not np.allclose(trajectory[90, 3], trajectory[0, 3])
        
        # Check 90-degree rotation
        expected_90 = R.from_euler('x', 90, degrees=True).apply(coordinates[2:])
        np.testing.assert_allclose(trajectory[90, 2:], expected_90, atol=1e-10)
    
    def test_find_fragments_for_bond_success(self):
        """Test successful fragment finding for bond."""
        mol = Mock()
        bond = (5, 7)
        
        # Create mock fragments
        fragment1 = {
            "atoms": np.array([3, 5, 8, 9]),
            "core_indices": np.array([1]),  # atom 5 is in core
            "coordinates": np.random.randn(4, 3)
        }
        fragment2 = {
            "atoms": np.array([1, 7, 10, 11]),
            "core_indices": np.array([1]),  # atom 7 is in core
            "coordinates": np.random.randn(4, 3)
        }
        
        # Properly configure the mock's fragments attribute
        fragments_dict = {0: fragment1, 1: fragment2}
        mol.fragments = fragments_dict
        mol.configure_mock(fragments=fragments_dict)
        
        result = _find_fragments_for_bond(mol, bond)
        
        assert result is not None
        assert len(result) == 2
        assert "fragment_True" in result
        assert "fragment_False" in result
    
    def test_find_fragments_for_bond_failure(self):
        """Test fragment finding when bond atoms not in cores."""
        mol = Mock()
        bond = (5, 7)
        
        # Create fragments where bond atoms are not in cores
        fragment1 = {
            "atoms": np.array([3, 5, 8, 9]),
            "core_indices": np.array([0]),  # atom 3 is in core, not 5
            "coordinates": np.random.randn(4, 3)
        }
        
        # Properly configure the mock's fragments attribute
        fragments_dict = {0: fragment1}
        mol.fragments = fragments_dict
        mol.configure_mock(fragments=fragments_dict)
        
        result = _find_fragments_for_bond(mol, bond)
        
        assert result is None


class TestFragmentAlignment:
    """Test fragment alignment functions."""
    
    def test_align_fragment_basic(self):
        """Test basic fragment alignment."""
        fragment = {
            "coordinates": np.array([
                [1, 2, 3],  # Will be centered at origin
                [2, 2, 3],  # Will be aligned to x-axis
                [0, 1, 1]
            ])
        }
        
        index1 = np.array([0])  # Center on first atom
        index2 = np.array([1])  # Align second atom to x-axis
        
        align_fragment(fragment, index1, index2)
        
        # First atom should be at origin
        np.testing.assert_allclose(fragment["coordinates"][0], [0, 0, 0], atol=1e-10)
        
        # Second atom should be on x-axis
        assert abs(fragment["coordinates"][1, 1]) < 1e-10  # y = 0
        assert abs(fragment["coordinates"][1, 2]) < 1e-10  # z = 0
        assert fragment["coordinates"][1, 0] > 0  # x > 0
    
    def test_align_fragment_empty_indices(self):
        """Test alignment with empty indices."""
        fragment = {"coordinates": np.array([[1, 2, 3]])}
        
        with pytest.raises(ValueError, match="Bond atom indices not found"):
            align_fragment(fragment, np.array([]), np.array([0]))
    
    def test_align_fragment_zero_bond_length(self):
        """Test alignment with zero bond length."""
        fragment = {
            "coordinates": np.array([
                [1, 2, 3],
                [1, 2, 3]  # Same position as first atom
            ])
        }
        
        # Should handle gracefully without crashing
        align_fragment(fragment, np.array([0]), np.array([1]))
        
        # First atom should still be at origin
        np.testing.assert_allclose(fragment["coordinates"][0], [0, 0, 0], atol=1e-10)


class TestFragmentCombination:
    """Test fragment combination functions."""
    
    def test_combine_fragments_basic(self):
        """Test basic fragment combination."""
        fragment1 = {
            "coordinates": np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
            "atoms": np.array([1, 2, 3]),
            "core_mask": np.array([True, True, False]),
            "priorities": np.array([1, 2, 3])
        }
        
        fragment2 = {
            "coordinates": np.array([[1, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]]),
            "atoms": np.array([2, 4, 5, 6]),
            "core_mask": np.array([True, True, False, False]),
            "priorities": np.array([2, 4, 5, 6])
        }
        
        # Remove atoms at indices 0 and 1 from fragment2 (duplicates)

        indices = {"first_in_first": np.array([0]), "second_in_first": np.array([1]), "first_in_second": np.array([0]), "second_in_second": np.array([1])}

        coords, atoms, mask, priorities = combine_fragments(fragment1, fragment2, indices)
        
        # Check shapes
        assert coords.shape == (5, 3)  # 3 from fragment1 + 2 from fragment2
        assert atoms.shape == (5,)
        assert mask.shape == (5,)
        assert priorities.shape == (5,)
        
        # Check atom order
        expected_atoms = np.array([1, 2, 3, 5, 6])
        np.testing.assert_array_equal(atoms, expected_atoms)
    

class TestNeighborFinding:
    """Test neighbor finding for dihedral calculations."""
    
    def test_find_neighbors_basic(self):
        """Test finding neighbors of bond atoms."""
        cn_matrix = np.array([
            [0, 1, 1, 0],  # Atom 0 connected to 1, 2
            [1, 0, 1, 1],  # Atom 1 connected to 0, 2, 3
            [1, 1, 0, 0],  # Atom 2 connected to 0, 1
            [0, 1, 0, 0]   # Atom 3 connected to 1
        ])
        
        bond = (1, 2)
        first_neighbors, second_neighbors = find_neighbors(bond, cn_matrix)
        
        # Atom 1's neighbors (excluding 2) should be [0, 3]
        assert set(first_neighbors) == {0, 3}
        # Atom 2's neighbor (excluding 1) should be [0]
        assert second_neighbors == [0]
    
    def test_find_neighbors_no_neighbors(self):
        """Test finding neighbors when none exist."""
        cn_matrix = np.array([
            [0, 1],
            [1, 0]
        ])
        
        bond = (0, 1)
        first_neighbors, second_neighbors = find_neighbors(bond, cn_matrix)
        
        assert first_neighbors == []
        assert second_neighbors == []
    
    def test_find_neighbors_multiple_neighbors(self):
        """Test finding neighbors when multiple exist."""
        cn_matrix = np.array([
            [0, 1, 1, 1],  # Atom 0 connected to 1, 2, 3
            [1, 0, 1, 0],  # Atom 1 connected to 0, 2
            [1, 1, 0, 0],  # Atom 2 connected to 0, 1
            [1, 0, 0, 0]   # Atom 3 connected to 0
        ])
        
        bond = (0, 1)
        first_neighbors, second_neighbors = find_neighbors(bond, cn_matrix)
        
        # Should return all neighbors
        assert set(first_neighbors) == {2, 3}  # Neighbors of 0 excluding 1
        assert second_neighbors == [2]         # Neighbor of 1 excluding 0


class TestAtropisomericIdealization:
    """Test atropisomeric structure idealization."""
    
    def test_idealize_atropisomer_basic(self):
        """Test basic atropisomeric idealization."""
        # Create coordinates for a dihedral of ~45 degrees
        coordinates = np.array([
            [1, 0, 0],   # First neighbor
            [0, 1, 0],   # First bond atom
            [0, 2, 0],   # Second bond atom
            [1, 3, 0],   # Second neighbor
            [4, 0, 1],   # Additional atom to rotate
            [5, 1, 1]    # Additional atom to rotate
        ])
        
        indices = np.array([0, 1, 2, 3])  # Dihedral atoms
        fragment = {"atoms": np.array([10, 11, 12, 13])}  # 4 atoms in first fragment
        
        # Test with current dihedral of 45° targeting 90°
        target_dihedral = 90.0
        
        original_coords = coordinates.copy()
        _idealize_atropisomer(coordinates, indices, fragment, target_dihedral)
        
        # Check that first 4 atoms (first fragment) didn't move
        np.testing.assert_array_equal(coordinates[:4], original_coords[:4])
        
        # Check that last 2 atoms were rotated
        assert not np.allclose(coordinates[4:], original_coords[4:])
    
    def test_idealize_atropisomer_insufficient_atoms(self):
        """Test idealization with insufficient atoms for dihedral."""
        coordinates = np.array([[0, 0, 0], [1, 0, 0]])
        indices = np.array([0, 1])  # Only 2 atoms
        fragment = {"atoms": np.array([10])}
        target_dihedral = 90.0
        
        with pytest.raises(ValueError, match="Need at least 4 atoms"):
            _idealize_atropisomer(coordinates, indices, fragment, target_dihedral)


class TestCoulombMatrix:
    """Test Coulomb matrix calculation."""
    
    def test_calculate_coulomb_matrix_basic(self):
        """Test basic Coulomb matrix calculation."""
        coordinates = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0]
        ])
        
        coulomb = _calculate_coulomb_matrix(coordinates)
        
        # Check shape
        assert coulomb.shape == (3, 3)
        
        # Check symmetry
        np.testing.assert_array_equal(coulomb, coulomb.T)
        
        # Check diagonal is zero
        np.testing.assert_array_equal(np.diag(coulomb), [0, 0, 0])
        
        # Check specific values
        assert np.allclose(coulomb[0, 1], 1.0)  # Distance = 1
        assert np.allclose(coulomb[0, 2], 1.0)  # Distance = 1
        assert np.allclose(coulomb[1, 2], 1/np.sqrt(2), atol=1e-8)  # Distance = sqrt(2)
    
    def test_calculate_coulomb_matrix_single_atom(self):
        """Test Coulomb matrix for single atom."""
        coordinates = np.array([[0, 0, 0]])
        
        coulomb = _calculate_coulomb_matrix(coordinates)
        
        assert coulomb.shape == (1, 1)
        assert coulomb[0, 0] == 0
    
    def test_calculate_coulomb_matrix_collinear(self):
        """Test Coulomb matrix for collinear atoms."""
        coordinates = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0]
        ])
        
        coulomb = _calculate_coulomb_matrix(coordinates)
        
        # Check expected values
        assert np.allclose(coulomb[0, 1], 1.0)      # Distance = 1
        assert np.allclose(coulomb[0, 2], 0.5)      # Distance = 2
        assert np.allclose(coulomb[1, 2], 1.0)      # Distance = 1

class TestFragmentMerging:
    """Test complete fragment merging process."""
    
    def test_merge_fragments_basic(self):
        """Test basic fragment merging with mocked complex operations."""
        mol = Mock()
        bond = (5, 7)
        
        # Create mock fragments where both fragments contain both bond atoms
        fragment1 = {
            "atoms": np.array([3, 5, 7, 8]),  # Contains both bond atoms 5 and 7
            "core_mask": np.array([False, True, False, False]),  # atom 5 is in core
            "coordinates": np.array([[0, 0, 0], [1, 0, 0], [1.5, 0, 0], [2, 0, 0]]),
            "priorities": np.array([3, 1, 2, 4])
        }
        fragment2 = {
            "atoms": np.array([5, 7, 9, 10]),  # Contains both bond atoms 5 and 7
            "core_mask": np.array([False, True, False, False]),  # atom 7 is in core
            "coordinates": np.array([[1, 0, 0], [1.5, 0, 0], [3, 0, 0], [4, 0, 0]]),
            "priorities": np.array([1, 2, 3, 4])
        }
        
        # Properly configure the mock's fragments attribute
        mol.fragments = {0: fragment1, 1: fragment2}
        mol.configure_mock(fragments={0: fragment1, 1: fragment2})
        
        # Set up the connectivity matrix
        cn_matrix = np.array([
            [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],  # Atom 0 connected to atoms 3, 5
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Atom 3 connected to atoms 0, 5
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Atom 5 connected to atoms 0, 3, 7
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Atom 7 connected to atoms 5, 9
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # Atom 9 connected to atom 7
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ])
        mol.cn_matrix = cn_matrix
        
        # Mock additional required attributes
        mol.coordinates = np.array([[0, 0, 0]] * 11)  # Mock coordinates for all atoms
        mol.unified_coulomb_matrix = np.zeros((11, 11))  # Mock unified coulomb matrix
        mol.rigidity_matrix = np.zeros((11, 11))  # Mock rigidity matrix
        
        # Mock complex operations to avoid deep setup issues
        with patch('molbar.topography.steric_hinderance._apply_atropisomeric_idealization') as mock_idealize:
            with patch('molbar.topography.steric_hinderance.Vector') as mock_vector:
                mock_vector_instance = Mock()
                mock_vector_instance.calculate_dihedral.return_value = 45.0
                mock_vector.return_value = mock_vector_instance
                
                result = merge_fragments(bond, mol)
                
                # Check result structure
                assert isinstance(result, dict)
                assert 0 in result  # Merged fragment
                
                merged = result[0]
                assert "coordinates" in merged
                assert "atoms" in merged
                assert "core_mask" in merged
                assert "core_indices" in merged
                assert "coulomb_matrix" in merged
                
                # Verify complex operations were attempted
                mock_idealize.assert_called_once()
    
    def test_merge_fragments_bond_not_found(self):
        """Test merging when bond atoms not found in fragments."""
        mol = Mock()
        bond = (99, 100)  # Non-existent atoms
        
        fragment1 = {
            "atoms": np.array([1, 2, 3]),
            "core_mask": np.array([True, False, False])
        }
        
        mol.fragments = {0: fragment1}
        
        with pytest.raises(ValueError, match="Bond atoms .* not found"):
            merge_fragments(bond, mol)


class TestIntegration:
    """Integration tests for the complete steric hindrance analysis."""
    
    @patch('molbar.topography.steric_hinderance.config')
    def test_analyze_hindered_single_bonds_complete(self, mock_config):
        """Test complete analysis pipeline."""
        mol = Mock()
        mol.coordinates = np.array([[0, 0, 0]] * 4)  # Mock coordinates for 4 atoms
        # Setup molecule properties  
        mol.rigidity_matrix = np.zeros((4, 4))  # No rigid bonds initially
        mol.cn_matrix = np.array([
            [0, 1, 0, 0],  # 0 connected to 1 only
            [1, 0, 1, 0],  # 1 connected to 0, 2
            [0, 1, 0, 1],  # 2 connected to 1, 3
            [0, 0, 1, 0]   # 3 connected to 2 only
        ])
        mol.cn = np.array([3, 3, 3, 3])  # All atoms have coordination 3
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "trigonal_planar", "trigonal_planar"]
        mol.atomic_numbers = np.array([6, 6, 6, 6])  # Carbon atoms (not nitrogen)
        mol.ring_atoms = set()  # No atoms in rings
        
        # Setup constraints properly
        mol.constraints = None
        
        # Setup fragments
        fragments_dict = {
            0: {
                "atoms": np.array([0, 1]),
                "core_indices": np.array([0, 1]),
                "coordinates": np.array([[0, 0, 0], [1, 0, 0]]),
                "core_mask": np.array([True, True])
            },
            1: {
                "atoms": np.array([2, 3]),
                "core_indices": np.array([0]),
                "coordinates": np.array([[2, 0, 0], [3, 0, 0]]),
                "core_mask": np.array([True, False])
            }
        }
        mol.fragments = fragments_dict
        mol.configure_mock(fragments=fragments_dict)
        
        # Mock steric model to predict hindrance
        mock_config.steric_model.predict.return_value = True
        
        # Mock trajectory generation to avoid complex setup
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.return_value = (np.random.randn(360, 4, 3), np.array([6, 6, 1, 1]), np.zeros((4,4)))
            
            # Mock Vector for dihedral calculation
            with patch('molbar.topography.steric_hinderance.Vector') as mock_vector:
                mock_vector_instance = Mock()
                mock_vector_instance.calculate_dihedral.return_value = 45.0
                mock_vector.return_value = mock_vector_instance
                
                # This should complete without errors
                _analyze_hindered_single_bonds(mol)
                
                # Verify that steric model was called
                assert mock_config.steric_model.predict.called
    
    def test_analyze_hindered_single_bonds_no_candidates(self):
        """Test analysis when no candidate bonds exist."""
        mol = Mock()
        
        # All bonds are rigid
        mol.rigidity_matrix = np.ones((3, 3))
        mol.cn_matrix = np.ones((3, 3)) - np.eye(3)
        
        # Should complete without error and without calling further analysis
        _analyze_hindered_single_bonds(mol)
    
    def test_analyze_hindered_single_bonds_no_valid_geometry(self):
        """Test analysis when no bonds pass geometry filter."""
        mol = Mock()
        
        mol.rigidity_matrix = np.zeros((3, 3))
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ])
        mol.cn = np.array([2, 2, 2])
        mol.geometry_classes = ["linear", "linear", "linear"]  # Not trigonal planar
        
        # Should complete without error
        _analyze_hindered_single_bonds(mol)
    
    @patch('molbar.topography.steric_hinderance.config')
    def test_analyze_hindered_single_bonds_no_hindrance(self, mock_config):
        """Test analysis when no bonds are hindered."""
        mol = Mock()
        
        mol.rigidity_matrix = np.zeros((3, 3))
        mol.cn_matrix = np.array([
            [0, 1, 0],  # 0 connected to 1 only (not 2, so no path exists)
            [1, 0, 1],  # 1 connected to 0, 2
            [0, 1, 0]   # 2 connected to 1 only (not 0)
        ])
        mol.cn = np.array([3, 3, 3])  # All coordination 3
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "trigonal_planar"]
        mol.atomic_numbers = np.array([6, 6, 6])  # Carbon atoms (not nitrogen)
        mol.ring_atoms = set()  # No atoms in rings
        
        # Setup constraints properly
        mol.constraints = None
        
        # Mock steric model to predict no hindrance
        mock_config.steric_model.predict.return_value = False
        
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.return_value = (np.random.randn(360, 3, 3), np.array([6, 6, 6]), None)
            
            # Should complete without merging fragments
            _analyze_hindered_single_bonds(mol)
            
            # Verify model was called but no merging occurred
            assert mock_config.steric_model.predict.called


class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_analyze_hindered_bonds_with_exceptions(self):
        """Test that exceptions in individual bond analysis don't crash the whole process."""
        mol = Mock()
        
        mol.rigidity_matrix = np.zeros((3, 3))
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ])
        mol.cn = np.array([2, 2, 2])
        mol.geometry_classes = ["trigonal_planar", "trigonal_planar", "trigonal_planar"]
        
        # Setup constraints properly
        mol.constraints = None
        
        # Mock trajectory generation to raise exception
        with patch('molbar.topography.steric_hinderance._generate_rotation_trajectory') as mock_traj:
            mock_traj.side_effect = Exception("Trajectory generation failed")
            
            # Should complete without crashing
            _analyze_hindered_single_bonds(mol)
    
    def test_fragment_merging_with_exceptions(self):
        """Test that exceptions in fragment merging are handled gracefully."""
        mol = Mock()
        hindered_bonds = [(0, 1), (1, 2)]
        
        # Mock merge_fragments to raise exception for first bond
        with patch('molbar.topography.steric_hinderance.merge_fragments') as mock_merge:
            mock_merge.side_effect = [Exception("Merge failed"), {"result": "success"}]
            
            from molbar.topography.steric_hinderance import _merge_fragments_for_hindered_bonds
            
            # Should handle exception and continue with second bond
            _merge_fragments_for_hindered_bonds(mol, hindered_bonds)
            
            assert mock_merge.call_count == 2


if __name__ == "__main__":
    TestCoulombMatrix().test_calculate_coulomb_matrix_basic()
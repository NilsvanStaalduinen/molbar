import pytest
import numpy as np
from unittest.mock import Mock, patch
from numpy.testing import assert_array_almost_equal

from molbar.chirality.chirality import (
    _determine_absolute_configuration,
    _recalculate_priorities,
    _update_fragment_configurations,
    _get_fragment_priorities,
    _get_fragment_connectivity_matrix,
    _get_fragment_distance_matrix,
    _get_chirality_barcode,
    _calculate_absconf_barcode
)


class TestDetermineAbsoluteConfiguration:
    """Test the _determine_absolute_configuration function."""
    
    def create_mock_molecule(self, has_chiral_fragments=True):
        """Create a mock molecule object for testing."""
        mol = Mock()
        mol.atomic_numbers = np.array([6, 6, 6, 1, 1, 1], dtype=float)
        mol.priorities = np.array([3, 2, 1, 4, 5, 6])
        mol.n_atoms = 6
        mol.unified_coulomb_matrix = np.eye(6)
        mol.cn = np.array([3, 3, 3, 1, 1, 1])
        
        # Create fragment data
        mol.fragments = {
            0: {
                "coordinates": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                "atoms": np.array([0, 1, 2]),
                "core_indices": np.array([0]),
                "priorities": np.array([3, 2, 1])
            },
            1: {
                "coordinates": np.array([[2, 0, 0], [3, 0, 0], [2, 1, 0]]),
                "atoms": np.array([3, 4, 5]),
                "core_indices": np.array([0]),
                "priorities": np.array([4, 5, 6])
            }
        }
        return mol
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    @patch('molbar.chirality.chirality._calculate_barcode')
    def test_basic_functionality(self, mock_calculate_barcode, mock_get_chirality):
        """Test basic functionality of _determine_absolute_configuration."""
        mol = self.create_mock_molecule()
        
        # Mock get_chirality_index
        mock_get_chirality.return_value = 1  # Chiral
        
        # Mock _calculate_barcode
        mock_calculate_barcode.return_value = (
            np.array([1, 2, 3, 4, 5, 6]),  # eigenvalues
            np.eye(6)  # eigenvectors
        )
        
        _determine_absolute_configuration(mol)
        
        # Check that flags are set
        assert mol.determined_chirality is True
        assert mol.analyzed_absolute_configuration is True
        
        # Check that G0 values are set for fragments
        assert mol.fragments[0]["G0"] == 1
        assert mol.fragments[1]["G0"] == 1
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    def test_no_chiral_fragments(self, mock_get_chirality):
        """Test behavior when no fragments are chiral."""
        mol = self.create_mock_molecule()
        
        # Mock get_chirality_index to return non-chiral
        mock_get_chirality.return_value = 0  # Non-chiral
        
        _determine_absolute_configuration(mol)
        
        # Check that flags are set
        assert mol.determined_chirality is True
        assert mol.analyzed_absolute_configuration is True
        
        # Check that G0 values are set to 0
        assert mol.fragments[0]["G0"] == 0
        assert mol.fragments[1]["G0"] == 0
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    @patch('molbar.chirality.chirality._calculate_barcode')
    @patch('molbar.chirality.chirality.rankdata')
    def test_priority_recalculation(self, mock_rankdata, mock_calculate_barcode, mock_get_chirality):
        """Test priority recalculation when chiral fragments are present."""
        mol = self.create_mock_molecule()
        
        # Mock get_chirality_index
        mock_get_chirality.return_value = 1  # Chiral
        
        # Mock _calculate_barcode
        mock_calculate_barcode.return_value = (
            np.array([1, 2, 3, 4, 5, 6]),  # eigenvalues
            np.eye(6)  # eigenvectors
        )
        
        # Mock rankdata to return different priorities
        mock_rankdata.return_value = np.array([1, 2, 3, 4, 5, 6])  # Different from original
        
        _determine_absolute_configuration(mol)
        
        # Verify that recalculation was triggered
        mock_calculate_barcode.assert_called_once()
        mock_rankdata.assert_called_once()


class TestRecalculatePriorities:
    """Test the _recalculate_priorities function."""
    
    @patch('molbar.chirality.chirality._calculate_barcode')
    @patch('molbar.chirality.chirality.rankdata')
    def test_recalculate_priorities(self, mock_rankdata, mock_calculate_barcode):
        """Test priority recalculation."""
        mol = Mock()
        mol.n_atoms = 3
        mol.unified_coulomb_matrix = np.eye(3)
        mol.cn = np.array([1, 2, 3])
        
        atomic_numbers = np.array([6, 7, 8])
        
        # Mock _calculate_barcode
        mock_calculate_barcode.return_value = (
            np.array([1, 2, 3]),  # eigenvalues
            np.eye(3)  # eigenvectors
        )
        
        # Mock rankdata
        expected_priorities = np.array([1, 2, 3])
        mock_rankdata.return_value = expected_priorities
        
        result = _recalculate_priorities(mol, atomic_numbers)
        
        assert_array_almost_equal(result, expected_priorities)
        mock_calculate_barcode.assert_called_once_with(
            mol.n_atoms, mol.unified_coulomb_matrix, atomic_numbers, mol.cn, return_eigenvec=True
        )


class TestUpdateFragmentConfigurations:
    """Test the _update_fragment_configurations function."""
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    def test_updates_fragments_with_chirality_change(self, mock_get_chirality):
        """Test that fragments are updated when their chirality changes after priority update."""
        mol = Mock()
        mol.priorities = np.array([1, 2, 3])
        mol.fragments = {
            0: {"G0": 0},  # Non-chiral fragment that might change
            1: {"G0": 1}   # Already chiral, won't be updated
        }
        
        fragment_absconf_data = {
            0: {
                'G0': 0,
                'atoms': np.array([0, 1]),
                "priorities": np.array([2, 1]),
                'coordinates': np.array([[0, 0, 0], [1, 0, 0]]),
                'core_indices': np.array([0])
            },
            1: {
                'G0': 1,
                'atoms': np.array([2]),
                "priorities": np.array([3]),
                'coordinates': np.array([[2, 0, 0]]),
                'core_indices': np.array([0])
            }
        }
        
        updated_priorities = np.array([3, 2, 1])  # Different from original
        
        # Mock get_chirality_index
        mock_get_chirality.return_value = 1  # Now chiral
        
        _update_fragment_configurations(mol, fragment_absconf_data, updated_priorities)
        
        # Check that the fragment's G0 was updated
        assert mol.fragments[0]["G0"] == 1
        # Fragment 1 should remain unchanged
        assert mol.fragments[1]["G0"] == 1


class TestGetFragmentPriorities:
    """Test the _get_fragment_priorities function."""
    
    def test_basic_functionality(self):
        """Test basic fragment priority calculation."""
        mol = Mock()
        mol.priorities = np.array([1, 2, 3, 4, 5, 6])
        mol.fragments = {
            0: {"atoms": np.array([0, 1, 2])},  # priorities: [1, 2, 3] -> sorted: [3, 2, 1]
            1: {"atoms": np.array([3, 4])},     # priorities: [4, 5] -> sorted: [5, 4]
            2: {"atoms": np.array([5])}         # priorities: [6] -> sorted: [6]
        }
        
        result = _get_fragment_priorities(mol)
        
        # Fragment 2 has highest priority (6) -> gets priority 3
        # Fragment 1 has second highest (5,4) -> gets priority 2  
        # Fragment 0 has lowest (3,2,1) -> gets priority 1
        expected = np.array([1, 2, 3])  # Fragment priorities (1-indexed)
        assert_array_almost_equal(result, expected)
    
    def test_empty_fragments(self):
        """Test with empty fragments."""
        mol = Mock()
        mol.fragments = {}
        
        result = _get_fragment_priorities(mol)
        
        assert len(result) == 0
    
    def test_single_fragment(self):
        """Test with single fragment."""
        mol = Mock()
        mol.priorities = np.array([1, 2, 3])
        mol.fragments = {
            0: {"atoms": np.array([0, 1, 2])}
        }
        
        result = _get_fragment_priorities(mol)
        
        expected = np.array([1])  # Only one fragment gets priority 1
        assert_array_almost_equal(result, expected)
    
    def test_no_fragments_attribute(self):
        """Test when molecule has no fragments attribute."""
        mol = Mock()
        del mol.fragments  # Remove fragments attribute
        
        result = _get_fragment_priorities(mol)
        
        assert len(result) == 0


class TestGetFragmentConnectivityMatrix:
    """Test the _get_fragment_connectivity_matrix function."""
    
    def test_basic_connectivity(self):
        """Test basic fragment connectivity matrix creation."""
        mol = Mock()
        mol.fragments = {
            0: {"atoms": np.array([0, 1]), "core_indices": np.array([1])},     # Fragment 0: atoms 0,1
            1: {"atoms": np.array([1, 2]), "core_indices": np.array([0])},     # Fragment 1: atoms 1,2 (shares atom 1 with fragment 0)
            2: {"atoms": np.array([3]), "core_indices": np.array([0])}         # Fragment 2: atom 3 (isolated)
        }
        
        connectivity_matrix = _get_fragment_connectivity_matrix(mol)
        
        # Check matrix structure
        assert connectivity_matrix.shape == (3, 3)
        assert connectivity_matrix[0, 1]  # Connected via shared atom 1
        assert connectivity_matrix[1, 0]  # Symmetric
        assert not connectivity_matrix[0, 2]  # No shared atoms
        assert not connectivity_matrix[1, 2]  # No shared atoms
        assert not connectivity_matrix[2, 0]  # Symmetric
        assert not connectivity_matrix[2, 1]  # Symmetric
    
    def test_empty_fragments(self):
        """Test with empty fragments."""
        mol = Mock()
        mol.fragments = {}
        
        connectivity_matrix = _get_fragment_connectivity_matrix(mol)
        
        assert connectivity_matrix.size == 0
    
    def test_no_connectivity(self):
        """Test fragments with no shared atoms."""
        mol = Mock()
        mol.fragments = {
            0: {"atoms": np.array([0]), "core_indices": np.array([0])},
            1: {"atoms": np.array([1]), "core_indices": np.array([0])},
            2: {"atoms": np.array([2]), "core_indices": np.array([0])}
        }
        
        connectivity_matrix = _get_fragment_connectivity_matrix(mol)
        
        # No connections should exist (only diagonal would be True if we set it)
        assert connectivity_matrix.shape == (3, 3)
        assert not np.any(connectivity_matrix)  # All False
    
    def test_no_fragments_attribute(self):
        """Test when molecule has no fragments attribute."""
        mol = Mock()
        del mol.fragments  # Remove fragments attribute
        
        connectivity_matrix = _get_fragment_connectivity_matrix(mol)
        
        assert connectivity_matrix.size == 0


class TestGetFragmentDistanceMatrix:
    """Test the _get_fragment_distance_matrix function."""
    
    def test_linear_connectivity(self):
        """Test distance matrix for linear connectivity."""
        # Create linear connectivity: 0-1-2
        adjacency_matrix = np.array([
            [False, True, False],   # Node 0 connected to 1
            [True, False, True],    # Node 1 connected to 0 and 2
            [False, True, False]    # Node 2 connected to 1
        ])
        
        dab = _get_fragment_distance_matrix(adjacency_matrix)
        
        expected = np.array([
            [1.0, 1.0, 0.5],  # Node 0: self=1, to 1=1/1, to 2=1/2
            [1.0, 1.0, 1.0],  # Node 1: to 0=1/1, self=1, to 2=1/1
            [0.5, 1.0, 1.0]   # Node 2: to 0=1/2, to 1=1/1, self=1
        ])
        
        assert_array_almost_equal(dab, expected)
    
    def test_disconnected_graph(self):
        """Test distance matrix for disconnected graph."""
        # Create disconnected graph: 0-1  2
        adjacency_matrix = np.array([
            [False, True, False],   # Node 0 connected to 1
            [True, False, False],   # Node 1 connected to 0
            [False, False, False]   # Node 2 isolated
        ])
        
        dab = _get_fragment_distance_matrix(adjacency_matrix)
        
        expected = np.array([
            [1.0, 1.0, 0.0],  # Node 0: self=1, to 1=1/1, to 2=no path=0
            [1.0, 1.0, 0.0],  # Node 1: to 0=1/1, self=1, to 2=no path=0
            [0.0, 0.0, 1.0]   # Node 2: to 0=no path=0, to 1=no path=0, self=1
        ])
        
        assert_array_almost_equal(dab, expected)
    
    def test_empty_matrix(self):
        """Test distance matrix for empty matrix."""
        adjacency_matrix = np.array([])
        
        dab = _get_fragment_distance_matrix(adjacency_matrix)
        
        assert dab.size == 0
    
    def test_single_node(self):
        """Test distance matrix for single node."""
        adjacency_matrix = np.array([[False]])  # Single node, no self-connection
        
        dab = _get_fragment_distance_matrix(adjacency_matrix)
        
        expected = np.array([[1.0]])  # Single node with self-distance 1
        assert_array_almost_equal(dab, expected)
    
    def test_fully_connected(self):
        """Test distance matrix for fully connected graph."""
        # All nodes connected to all others
        adjacency_matrix = np.array([
            [False, True, True],
            [True, False, True],
            [True, True, False]
        ])
        
        dab = _get_fragment_distance_matrix(adjacency_matrix)
        
        expected = np.array([
            [1.0, 1.0, 1.0],  # All distances are 1
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0]
        ])
        
        assert_array_almost_equal(dab, expected)


class TestGetChiralityBarcode:
    """Test the _get_chirality_barcode function."""
    
    @patch('molbar.chirality.chirality._get_fragment_connectivity_matrix')
    @patch('molbar.chirality.chirality._get_fragment_priorities')
    @patch('molbar.chirality.chirality._get_fragment_distance_matrix')
    @patch('molbar.chirality.chirality._calculate_absconf_barcode')
    def test_chirality_barcode_calculation(self, mock_calc_barcode, mock_dist_matrix, 
                                         mock_priorities, mock_connectivity):
        """Test chirality barcode calculation."""
        mol = Mock()
        mol.fragments = {
            0: {"G0": 1},
            1: {"G0": 0},
            2: {"G0": -1}
        }
        
        # Mock dependencies
        mock_connectivity_matrix = np.eye(3, dtype=bool)
        mock_connectivity.return_value = mock_connectivity_matrix
        
        mock_priorities.return_value = np.array([1, 2, 3])
        mock_dist_matrix.return_value = np.eye(3)
        expected_spectrum = np.array([1, 2, 3])
        mock_calc_barcode.return_value = expected_spectrum
        
        _get_chirality_barcode(mol)
        
        # Verify that the spectrum was set
        assert_array_almost_equal(mol.chirality_spectrum, expected_spectrum)
        
        # Verify function calls
        mock_connectivity.assert_called_once_with(mol)
        mock_priorities.assert_called_once_with(mol)
        mock_dist_matrix.assert_called_once_with(mock_connectivity_matrix)
        
        # Verify calc_barcode was called with correct parameters
        mock_calc_barcode.assert_called_once()
        call_args = mock_calc_barcode.call_args[0]
        assert call_args[0] == 3  # n_fragments
        assert_array_almost_equal(call_args[1], np.eye(3))  # distance matrix
        assert call_args[2] == [1, 0, -1]  # G0 values
        assert_array_almost_equal(call_args[3], np.array([1, 2, 3]))  # priorities


class TestCalculateAbsconfBarcode:
    """Test the _calculate_absconf_barcode function."""
    
    def test_basic_calculation(self):
        """Test basic barcode calculation."""
        n_fragments = 2
        matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
        abs_conf_indices = [1, -1]
        priorities = np.array([2, 3])
        
        spectrum = _calculate_absconf_barcode(n_fragments, matrix, abs_conf_indices, priorities)
        
        # Should return eigenvalues scaled by 10
        assert len(spectrum) == 2
        assert np.all(np.isfinite(spectrum))
    
    def test_empty_fragments(self):
        """Test with zero fragments."""
        spectrum = _calculate_absconf_barcode(0, np.array([]), [], np.array([]))
        
        assert len(spectrum) == 0
    
    def test_single_fragment(self):
        """Test with single fragment."""
        n_fragments = 1
        matrix = np.array([[1.0]])
        abs_conf_indices = [1]
        priorities = np.array([1])
        
        spectrum = _calculate_absconf_barcode(n_fragments, matrix, abs_conf_indices, priorities)
        
        # Single fragment: diagonal = 1*1 = 1, spectrum = [1*10] = [10]
        expected = np.array([10.0])
        assert_array_almost_equal(spectrum, expected)
    
    def test_zero_configuration_indices(self):
        """Test with all zero configuration indices."""
        n_fragments = 2
        matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
        abs_conf_indices = [0, 0]  # All achiral
        priorities = np.array([1, 2])
        
        spectrum = _calculate_absconf_barcode(n_fragments, matrix, abs_conf_indices, priorities)
        
        # All zeros should give zero spectrum
        expected = np.array([0.0, 0.0])
        assert_array_almost_equal(spectrum, expected)
    
    def test_input_validation(self):
        """Test input validation."""
        n_fragments = 2
        matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
        
        # Wrong abs_conf_indices length
        with pytest.raises(ValueError, match="abs_conf_indices length"):
            _calculate_absconf_barcode(n_fragments, matrix, [1], np.array([1, 2]))
        
        # Wrong priorities length
        with pytest.raises(ValueError, match="priorities length"):
            _calculate_absconf_barcode(n_fragments, matrix, [1, 1], np.array([1]))
        
        # Wrong matrix shape
        with pytest.raises(ValueError, match="matrix shape"):
            _calculate_absconf_barcode(n_fragments, np.array([[1]]), [1, 1], np.array([1, 2]))
    
    def test_scaling_factor(self):
        """Test that eigenvalues are properly scaled by 10."""
        n_fragments = 1
        matrix = np.array([[0.1]])  # Small eigenvalue
        abs_conf_indices = [1]
        priorities = np.array([1])
        
        spectrum = _calculate_absconf_barcode(n_fragments, matrix, abs_conf_indices, priorities)
        
        # Expected: 0.1 * 1 * 1 = 0.1, scaled by 10 = 1.0
        expected = np.array([1.0])
        assert_array_almost_equal(spectrum, expected)


class TestChiralityIntegration:
    """Integration tests for the chirality module."""
    
    def create_realistic_molecule(self):
        """Create a realistic molecule for integration testing."""
        mol = Mock()
        mol.atomic_numbers = np.array([6, 6, 6, 1, 1, 1, 1, 1, 1], dtype=float)
        mol.priorities = np.array([7, 8, 9, 1, 2, 3, 4, 5, 6])
        mol.n_atoms = 9
        mol.unified_coulomb_matrix = np.eye(9) * 0.1  # Small values
        mol.cn = np.array([3, 3, 3, 1, 1, 1, 1, 1, 1])
        
        # Three fragments: each carbon with its hydrogens
        mol.fragments = {
            0: {
                "coordinates": np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]),
                "atoms": np.array([0, 3, 4, 5]),
                "core_indices": np.array([0]),
                "priorities": np.array([7, 1, 2, 3])
            },
            1: {
                "coordinates": np.array([[1, 0, 0], [1.5, 0, 0], [1, 0.5, 0]]),
                "atoms": np.array([1, 6, 7]),
                "core_indices": np.array([0]),
                "priorities": np.array([8, 4, 5])
            },
            2: {
                "coordinates": np.array([[2, 0, 0], [2.5, 0, 0]]),
                "atoms": np.array([2, 8]),
                "core_indices": np.array([0]),
                "priorities": np.array([9, 6])
            }
        }
        return mol
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    def test_full_workflow_no_chirality(self, mock_get_chirality):
        """Test complete workflow when no fragments are chiral."""
        mol = self.create_realistic_molecule()
        
        # Mock get_chirality_index to return no chirality
        mock_get_chirality.return_value = 0
        
        # Test determine absolute configuration
        _determine_absolute_configuration(mol)
        
        assert mol.determined_chirality is True
        assert mol.analyzed_absolute_configuration is True
        
        # All fragments should have G0 = 0
        for fragment in mol.fragments.values():
            assert fragment["G0"] == 0
        
        # Test chirality barcode
        _get_chirality_barcode(mol)
        
        # Should have chirality spectrum
        assert hasattr(mol, 'chirality_spectrum')
        assert len(mol.chirality_spectrum) == 3  # Three fragments
    
    @patch('molbar.chirality.chirality.get_chirality_index')
    @patch('molbar.chirality.chirality._calculate_barcode')
    def test_full_workflow_with_chirality(self, mock_calculate_barcode, mock_get_chirality):
        """Test complete workflow when fragments are chiral."""
        mol = self.create_realistic_molecule()
        
        # Mock get_chirality_index to return mixed chirality
        # Use a cycling pattern to handle multiple calls
        chirality_values = [1, 0, -1]  # R, achiral, S
        mock_get_chirality.side_effect = lambda *args, **kwargs: chirality_values.pop(0) if chirality_values else 0
        
        # Mock _calculate_barcode
        mock_calculate_barcode.return_value = (
            np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]),  # eigenvalues
            np.eye(9)  # eigenvectors
        )
        
        # Test determine absolute configuration
        _determine_absolute_configuration(mol)
        
        assert mol.determined_chirality is True
        assert mol.analyzed_absolute_configuration is True
        
        # Check G0 values - they should be set based on the first three calls
        # Note: The exact values depend on the order of fragment processing
        fragment_G0s = [mol.fragments[i]["G0"] for i in sorted(mol.fragments.keys())]
        assert 1 in fragment_G0s   # At least one R
        assert 0 in fragment_G0s   # At least one achiral
        assert -1 in fragment_G0s  # At least one S
        
        # Test chirality barcode
        _get_chirality_barcode(mol)
        
        # Should have chirality spectrum
        assert hasattr(mol, 'chirality_spectrum')
        assert len(mol.chirality_spectrum) == 3
    
    def test_fragment_graph_construction(self):
        """Test fragment connectivity matrix construction with realistic data."""
        mol = Mock()
        mol.fragments = {
            0: {"atoms": np.array([0, 1, 2]), "core_indices": np.array([2])},      # Fragment 0
            1: {"atoms": np.array([2, 3, 4]), "core_indices": np.array([0, 2])},      # Fragment 1 (shares atom 2)
            2: {"atoms": np.array([4, 5, 6]), "core_indices": np.array([0])},      # Fragment 2 (shares atom 4)
            3: {"atoms": np.array([7, 8]), "core_indices": np.array([0])}          # Fragment 3 (isolated)
        }
        
        connectivity_matrix = _get_fragment_connectivity_matrix(mol)
        
        # Check connectivity
        assert connectivity_matrix.shape == (4, 4)
        assert connectivity_matrix[0, 1]  # Connected via atom 2
        assert connectivity_matrix[1, 2]  # Connected via atom 4
        assert not connectivity_matrix[0, 2]  # Not directly connected
        assert not connectivity_matrix[3, 0]  # Fragment 3 is isolated
        assert not connectivity_matrix[3, 1]
        assert not connectivity_matrix[3, 2]
        
        # Test distance matrix
        dab = _get_fragment_distance_matrix(connectivity_matrix)
        
        assert dab.shape == (4, 4)
        assert dab[0, 1] == 1.0  # Direct connection
        assert dab[1, 2] == 1.0  # Direct connection
        assert dab[0, 2] == 0.5  # Distance 2, so 1/2
        assert dab[0, 3] == 0.0  # No path
    
    def test_priority_calculation_edge_cases(self):
        """Test fragment priority calculation with edge cases."""
        mol = Mock()
        
        # Test fragments with same priority patterns
        mol.priorities = np.array([1, 2, 3, 1, 2, 3])
        mol.fragments = {
            0: {"atoms": np.array([0, 1, 2])},  # priorities: [1, 2, 3] -> [3, 2, 1]
            1: {"atoms": np.array([3, 4, 5])}   # priorities: [1, 2, 3] -> [3, 2, 1] (same!)
        }
        
        priorities = _get_fragment_priorities(mol)
        
        # Both fragments have identical priority patterns, so they should get the same priority
        assert len(priorities) == 2
        assert np.all(priorities >= 1)
        assert np.all(priorities <= 2)
        assert len(np.unique(priorities)) == 1  # Should be same priorities for identical patterns
        assert np.all(priorities == 1)  # Both should get priority 1


if __name__ == "__main__":
    pytest.main([__file__])

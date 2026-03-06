"""
Comprehensive unit and integration tests for molbar.topography.topography module.

This module tests the molecular topography analysis functionality including:
- Connected components analysis 
- Fragment idealization and optimization
- Topography barcode computation
- Debug directory management
- Error handling and edge cases
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from numpy.testing import assert_array_almost_equal

from molbar.topography.topography import (
    _find_connected_components,
    _setup_debug_directory,
    _get_topography_barcode,
    _idealize_fragments,
    _idealize_fragment
)


class TestFindConnectedComponents:
    """Test suite for the connected components algorithm."""
    
    def test_single_component(self):
        """Test graph with single connected component."""
        # Simple triangle graph
        adjacency = np.array([
            [0, 1, 1],
            [1, 0, 1], 
            [1, 1, 0]
        ])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 1
        assert components[0] == {0, 1, 2}
    
    def test_multiple_components(self):
        """Test graph with multiple connected components."""
        # Two separate pairs
        adjacency = np.array([
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0]
        ])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 2
        component_sets = [comp for comp in components]
        assert {0, 1} in component_sets
        assert {2, 3} in component_sets
    
    def test_isolated_nodes(self):
        """Test graph with isolated nodes."""
        # Three isolated nodes
        adjacency = np.array([
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 3
        component_sets = [comp for comp in components]
        assert {0} in component_sets
        assert {1} in component_sets
        assert {2} in component_sets
    
    def test_linear_chain(self):
        """Test linear chain graph."""
        # Linear chain: 0-1-2-3
        adjacency = np.array([
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0]
        ])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 1
        assert components[0] == {0, 1, 2, 3}
    
    def test_empty_graph(self):
        """Test empty graph."""
        adjacency = np.zeros((0, 0))
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 0
    
    def test_single_node(self):
        """Test single node graph."""
        adjacency = np.array([[0]])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 1
        assert components[0] == {0}
    
    def test_complex_graph(self):
        """Test more complex graph structure."""
        # Mixed structure with cycles and branches
        adjacency = np.array([
            [0, 1, 1, 0, 0, 0],
            [1, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0]
        ])
        
        components = _find_connected_components(adjacency)
        
        assert len(components) == 2
        component_sets = [comp for comp in components]
        assert {0, 1, 2, 3} in component_sets
        assert {4, 5} in component_sets


class TestSetupDebugDirectory:
    """Test suite for debug directory setup."""
    
    def create_mock_molecule(self, write_trj=False, filepath="/tmp/test.mol"):
        """Create mock molecule object."""
        mol = Mock()
        mol.write_trj = write_trj
        mol.filepath = filepath
        return mol
    
    @patch('molbar.topography.topography._get_debug_path')
    def test_no_debug_when_write_trj_false(self, mock_get_debug_path):
        """Test that no debug directory is created when write_trj is False."""
        mol = self.create_mock_molecule(write_trj=False)
        
        result = _setup_debug_directory(mol)
        
        assert result is None
        mock_get_debug_path.assert_not_called()
    
    @patch('molbar.topography.topography._get_debug_path')
    @patch('molbar.topography.topography.os.path.exists')
    @patch('molbar.topography.topography.os.makedirs')
    def test_create_new_debug_directory(self, mock_makedirs, mock_exists, mock_get_debug_path):
        """Test creation of new debug directory."""
        mol = self.create_mock_molecule(write_trj=True, filepath="/tmp/test.mol")
        debug_path = "/tmp/debug_test"
        
        mock_get_debug_path.return_value = debug_path
        mock_exists.return_value = False
        
        result = _setup_debug_directory(mol)
        
        assert result == debug_path
        mock_get_debug_path.assert_called_once_with(mol.filepath)
        mock_exists.assert_called_once_with(debug_path)
        mock_makedirs.assert_called_once_with(debug_path, exist_ok=True)
    
    @patch('molbar.topography.topography._get_debug_path')
    @patch('molbar.topography.topography.os.path.exists')
    @patch('molbar.topography.topography.shutil.rmtree')
    @patch('molbar.topography.topography.os.makedirs')
    def test_replace_existing_debug_directory(self, mock_makedirs, mock_rmtree, mock_exists, mock_get_debug_path):
        """Test replacement of existing debug directory."""
        mol = self.create_mock_molecule(write_trj=True, filepath="/tmp/test.mol")
        debug_path = "/tmp/debug_test"
        
        mock_get_debug_path.return_value = debug_path
        mock_exists.return_value = True
        
        result = _setup_debug_directory(mol)
        
        assert result == debug_path
        mock_rmtree.assert_called_once_with(debug_path)
        mock_makedirs.assert_called_once_with(debug_path, exist_ok=True)


class TestGetTopographyBarcode:
    """Test suite for topography barcode computation."""
    
    def create_mock_molecule(self, has_determined_topography=False):
        """Create mock molecule for testing."""
        mol = Mock()
        mol.n_atoms = 5
        mol.atomic_numbers = np.array([6, 6, 6, 1, 1])
        mol.cn = np.array([3, 2, 2, 1, 1])
        mol.unified_coulomb_matrix = np.random.rand(5, 5)
        
        if has_determined_topography:
            mol.determined_topography = True
        
        return mol
    
    @patch('molbar.topography.topography._idealize_fragments')
    @patch('molbar.topography.topography._calculate_barcode')
    def test_barcode_with_existing_topography(self, mock_calculate_barcode, mock_idealize_fragments):
        """Test barcode computation when topography already determined."""
        mol = self.create_mock_molecule(has_determined_topography=True)
        expected_spectrum = np.array([1.0, 2.0, 3.0])
        mock_calculate_barcode.return_value = (expected_spectrum, None)
        
        _get_topography_barcode(mol)
        
        # Should not call idealize_fragments
        mock_idealize_fragments.assert_not_called()
        
        # Should call barcode calculation
        mock_calculate_barcode.assert_called_once_with(
            mol.n_atoms,
            mol.unified_coulomb_matrix,
            mol.atomic_numbers,
            mol.cn,
            return_eigenvec=False
        )
        
        # Check result
        assert_array_almost_equal(mol.topography_spectrum, expected_spectrum)
    
    @patch('molbar.topography.topography._idealize_fragments')
    @patch('molbar.topography.topography._calculate_barcode')
    def test_barcode_without_existing_topography(self, mock_calculate_barcode, mock_idealize_fragments):
        """Test barcode computation when topography needs to be determined."""
        mol = self.create_mock_molecule(has_determined_topography=False)
        # Make sure the attribute doesn't exist
        if hasattr(mol, 'determined_topography'):
            delattr(mol, 'determined_topography')
            
        expected_spectrum = np.array([1.5, 2.5, 3.5])
        mock_calculate_barcode.return_value = (expected_spectrum, None)
        
        _get_topography_barcode(mol)
        
        # Should call idealize_fragments first
        mock_idealize_fragments.assert_called_once_with(mol)
        
        # Should call barcode calculation
        mock_calculate_barcode.assert_called_once()
        
        # Check result
        assert_array_almost_equal(mol.topography_spectrum, expected_spectrum)


class TestIdealizeFragments:
    """Test suite for fragment idealization."""
    
    def create_mock_molecule(self):
        """Create comprehensive mock molecule for testing."""
        mol = Mock()
        mol.n_atoms = 6
        mol.write_trj = False
        mol.filepath = "/tmp/test.mol"
        
        # Create simple rigidity matrix: two connected components
        mol.rigidity_matrix = np.array([
            [0.0, 0.8, 0.8, 0.0, 0.0, 0.0],
            [0.8, 0.0, 0.8, 0.0, 0.0, 0.0],
            [0.8, 0.8, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.8, 0.8],
            [0.0, 0.0, 0.0, 0.8, 0.0, 0.8],
            [0.0, 0.0, 0.0, 0.8, 0.8, 0.0]
        ])
        
        mol.cn = np.array([2, 2, 2, 2, 2, 2])
        mol.bond_constraints = [
            {"nodes": [0, 1], "distance": 1.5},
            {"nodes": [1, 2], "distance": 1.4}
        ]
        
        return mol
    
    @patch('molbar.topography.topography._setup_debug_directory')
    @patch('molbar.topography.topography._idealize_fragment')
    def test_basic_fragment_idealization(self, mock_idealize_fragment, mock_setup_debug):
        """Test basic fragment idealization process."""
        mol = self.create_mock_molecule()
        mock_setup_debug.return_value = None
        
        # Mock fragment optimization results
        fragment1_atoms = np.array([0, 1, 2])
        fragment1_coulomb = np.random.rand(3, 3)
        fragment2_atoms = np.array([3, 4, 5])
        fragment2_coulomb = np.random.rand(3, 3)
        
        mock_idealize_fragment.side_effect = [
            (fragment1_atoms, fragment1_coulomb),
            (fragment2_atoms, fragment2_coulomb)
        ]
        
        _idealize_fragments(mol)
        
        # Check that topography was marked as determined
        assert mol.determined_topography is True
        
        # Check that fragment optimization was called for each fragment
        assert mock_idealize_fragment.call_count == 2
        
        # Check that unified Coulomb matrix was created
        assert hasattr(mol, 'unified_coulomb_matrix')
        assert mol.unified_coulomb_matrix.shape == (6, 6)
    
    @patch('molbar.topography.topography._setup_debug_directory')
    @patch('molbar.topography.topography._idealize_fragment')
    def test_fragment_filtering_by_cn(self, mock_idealize_fragment, mock_setup_debug):
        """Test that fragments are filtered based on cn values."""
        mol = self.create_mock_molecule()
        # Set cn values so some single atoms are excluded
        mol.cn = np.array([1, 2, 2, 1, 2, 2])  # atoms 0,3 have cn=1
        
        # Create rigidity matrix with isolated atoms
        mol.rigidity_matrix = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # isolated atom 0
            [0.0, 0.0, 0.8, 0.0, 0.0, 0.0],  # connected to 2
            [0.0, 0.8, 0.0, 0.0, 0.0, 0.0],  # connected to 1
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # isolated atom 3
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.8],  # connected to 5
            [0.0, 0.0, 0.0, 0.0, 0.8, 0.0]   # connected to 4
        ])
        
        mock_setup_debug.return_value = None
        mock_idealize_fragment.return_value = (np.array([0]), np.random.rand(1, 1))
        
        _idealize_fragments(mol)
        
        # Should process 2 fragments: {1,2} and {4,5} 
        # Single atoms 0,3 excluded due to cn=1
        expected_calls = 2
        assert mock_idealize_fragment.call_count == expected_calls
    
    @patch('molbar.topography.topography._setup_debug_directory')
    @patch('molbar.topography.topography._idealize_fragment')
    def test_bond_constraints_application(self, mock_idealize_fragment, mock_setup_debug):
        """Test that bond constraints are properly applied to unified matrix."""
        mol = self.create_mock_molecule()
        mock_setup_debug.return_value = None
        
        # Create simple single fragment for easier testing
        mol.rigidity_matrix = np.ones((6, 6)) * 0.8
        np.fill_diagonal(mol.rigidity_matrix, 0.0)
        
        fragment_atoms = np.array([0, 1, 2, 3, 4, 5])
        fragment_coulomb = np.random.rand(6, 6)
        mock_idealize_fragment.return_value = (fragment_atoms, fragment_coulomb)
        
        _idealize_fragments(mol)
        
        # Check that bond constraints were applied
        unified_matrix = mol.unified_coulomb_matrix
        
        # Bond constraint: atoms 0-1, distance 1.5 -> matrix value should be 1/1.5
        expected_value = 1.0 / 1.5
        assert abs(unified_matrix[0, 1] - expected_value) < 1e-10
        assert abs(unified_matrix[1, 0] - expected_value) < 1e-10
        
        # Bond constraint: atoms 1-2, distance 1.4 -> matrix value should be 1/1.4
        expected_value = 1.0 / 1.4
        assert abs(unified_matrix[1, 2] - expected_value) < 1e-10
        assert abs(unified_matrix[2, 1] - expected_value) < 1e-10
    
    @patch('molbar.topography.topography._setup_debug_directory')
    @patch('molbar.topography.topography._idealize_fragment')
    def test_nan_handling_in_coulomb_matrix(self, mock_idealize_fragment, mock_setup_debug):
        """Test proper handling of NaN values in Coulomb matrices."""
        mol = self.create_mock_molecule()
        mock_setup_debug.return_value = None
        
        # Create fragment with NaN values
        fragment_atoms = np.array([0, 1, 2])
        fragment_coulomb = np.array([
            [0.0, 1.0, np.nan],
            [1.0, 0.0, 2.0],
            [np.nan, 2.0, 0.0]
        ])
        
        mock_idealize_fragment.return_value = (fragment_atoms, fragment_coulomb)
        
        _idealize_fragments(mol)
        
        # Check that NaN values were handled properly
        unified_matrix = mol.unified_coulomb_matrix
        assert not np.any(np.isnan(unified_matrix))


class TestIdealizeFragment:
    """Test suite for single fragment idealization."""
    
    def create_mock_molecule(self):
        """Create mock molecule for fragment testing."""
        mol = Mock()
        mol.neighbors = {
            0: [1],
            1: [0, 2], 
            2: [1, 3],
            3: [2]
        }
        mol.cn_matrix = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0]
        ])
        mol.elements = np.array(['C', 'C', 'C', 'H'])
        mol.atomic_numbers = np.array([6, 6, 6, 1])
        mol.priorities = np.array([1, 2, 3, 4])
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0]
        ])
        mol.masses = np.array([12.0, 12.0, 12.0, 1.0])
        mol.metal_atoms = np.array([], dtype=int)
        mol.bond_constraints = [
            {"nodes": [0, 1], "distance": 1.5},
            {"nodes": [1, 2], "distance": 1.4}
        ]
        mol.angle_constraints = [
            {"nodes": [0, 1, 2], "angle": 120.0}
        ]
        mol.dihedral_constraints = []
        mol.filepath = "/tmp/test.mol"
        mol.fragments = {}  # Initialize fragments dictionary
        
        return mol
    
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_adjacent_atoms_inclusion(self, mock_anctrust_class):
        """Test that adjacent atoms are included in fragment optimization."""
        mol = self.create_mock_molecule()
        fragment = {1, 2}  # Core atoms 1, 2
        
        # Mock optimizer
        mock_optimizer = Mock()
        optimized_coords = np.array([
            [0.0, 0.0, 0.0],  # atom 0 (adjacent)
            [1.0, 0.0, 0.0],  # atom 1 (core)
            [2.0, 0.0, 0.0],  # atom 2 (core)
            [3.0, 0.0, 0.0]   # atom 3 (adjacent)
        ])
        mock_optimizer.optimize.return_value = (True, -100.0, optimized_coords, 50, "Converged")
        mock_anctrust_class.return_value = mock_optimizer
        
        atoms, coulomb_matrix = _idealize_fragment(mol, fragment, fragment_id=0)
        
        # Should include both core atoms and their neighbors
        expected_atoms = np.array([0, 1, 2, 3])  # All atoms
        assert_array_almost_equal(atoms, expected_atoms)
        
        # Check that coordinates for all atoms were passed to optimizer
        optimizer_call_args = mock_optimizer.optimize.call_args[0]
        passed_coordinates = optimizer_call_args[0]
        assert passed_coordinates.shape == (4, 3)
    
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_fragment_data_storage(self, mock_anctrust_class):
        """Test that fragment data is stored correctly in molecule."""
        mol = self.create_mock_molecule()
        fragment = {1, 2}
        
        mock_optimizer = Mock()
        final_coords = np.random.rand(4, 3)
        mock_optimizer.optimize.return_value = (True, -150.0, final_coords, 75, "converged")
        mock_anctrust_class.return_value = mock_optimizer
        
        atoms, coulomb_matrix =_idealize_fragment(mol, fragment, fragment_id=5)
        
        # Check that fragment data was stored
        assert hasattr(mol, 'fragments')
        assert 5 in mol.fragments
        
        fragment_data = mol.fragments[5]
        assert fragment_data['final_energy'] == -150.0
        assert fragment_data['convergence'] is True
        assert_array_almost_equal(fragment_data['atoms'], atoms)
        assert_array_almost_equal(fragment_data['coordinates'], final_coords)
        assert_array_almost_equal(fragment_data['coulomb_matrix'], coulomb_matrix)
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_coulomb_matrix_computation(self, mock_anctrust_class):
        """Test Coulomb matrix computation from optimized coordinates."""
        mol = self.create_mock_molecule()
        fragment = {1, 2}
        
        # Set up specific optimized coordinates
        optimized_coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0]
        ])
        
        mock_optimizer = Mock()
        mock_optimizer.optimize.return_value = (True, -100.0, optimized_coords, 50, "Converged")
        mock_anctrust_class.return_value = mock_optimizer
        
        atoms, coulomb_matrix =_idealize_fragment(mol, fragment, fragment_id=0)
        
        # Check Coulomb matrix properties
        assert coulomb_matrix.shape == (4, 4)
        assert np.all(np.diag(coulomb_matrix) == 0)  # Diagonal should be zero
        assert np.allclose(coulomb_matrix, coulomb_matrix.T)  # Should be symmetric
        
        # Check specific values: distance 1.0 -> Coulomb value 1.0
        assert abs(coulomb_matrix[0, 1] - 1.0) < 1e-10
        assert abs(coulomb_matrix[1, 2] - 1.0) < 1e-10
        assert abs(coulomb_matrix[2, 3] - 1.0) < 1e-10


class TestTopographyIntegration:
    """Integration tests for the topography module."""
    
    def create_realistic_molecule(self):
        """Create a realistic molecule for integration testing."""
        mol = Mock()
        
        # Simple water-like molecule with some extensions
        mol.n_atoms = 5
        mol.filepath = "/tmp/water_extended.mol"
        mol.write_trj = False
        
        # Connectivity: 0-1-2, 3-4 (two fragments)
        mol.rigidity_matrix = np.array([
            [0.0, 0.8, 0.0, 0.0, 0.0],
            [0.8, 0.0, 0.8, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.8],
            [0.0, 0.0, 0.0, 0.8, 0.0]
        ])
        
        mol.cn = np.array([2, 2, 2, 2, 2])  # All atoms have cn > 1 to ensure fragments are processed
        mol.neighbors = {
            0: [1], 1: [0, 2], 2: [1], 3: [4], 4: [3]
        }
        
        mol.cn_matrix = np.array([
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 0.0]
        ])
        
        mol.elements = np.array(['O', 'H', 'H', 'C', 'H'])
        mol.atomic_numbers = np.array([8, 1, 1, 6, 1])
        mol.priorities = np.array([1, 2, 3, 4, 5])
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0]
        ])
        mol.masses = np.array([16.0, 1.0, 1.0, 12.0, 1.0])
        mol.metal_atoms = np.array([])  # No metal atoms
        mol.bond_constraints = [
            {"nodes": [0, 1], "distance": 0.96},
            {"nodes": [0, 2], "distance": 0.96},
            {"nodes": [3, 4], "distance": 1.1}
        ]
        mol.angle_constraints = [
            {"nodes": [1, 0, 2], "angle": 104.5}
        ]
        mol.dihedral_constraints = []
        mol.fragments = {}  # Initialize fragments dictionary
        
        return mol
    
    @patch('molbar.topography.topography.MolBarOpt')
    @patch('molbar.topography.topography._calculate_barcode')
    def test_complete_topography_workflow(self, mock_calculate_barcode, mock_anctrust_class):
        """Test complete topography analysis workflow.""" 
        mol = self.create_realistic_molecule()
        
        # Ensure topography hasn't been determined yet
        if hasattr(mol, 'determined_topography'):
            delattr(mol, 'determined_topography')
        
        # Mock optimizer that returns coordinates matching input
        mock_optimizer = Mock()
        def mock_optimize_side_effect(coords, trajectory_file=None, final_geometry_file=None, verbose=True):
            # Return coordinates with same shape as input
            n_atoms = coords.shape[0]
            optimized_coords = np.random.rand(n_atoms, 3)
            return (True, -100.0, optimized_coords, 25, "Converged")
        
        mock_optimizer.optimize.side_effect = mock_optimize_side_effect
        mock_anctrust_class.return_value = mock_optimizer
        
        # Mock barcode calculation
        expected_spectrum = np.array([0.5, 1.0, 1.5, 2.0])
        mock_calculate_barcode.return_value = (expected_spectrum, None)
        
        # Run complete workflow
        _get_topography_barcode(mol)
        
        # Verify fragment optimization was called (2 fragments)
        assert mock_optimizer.optimize.call_count == 2
        
        # Verify barcode calculation was called
        mock_calculate_barcode.assert_called_once()
        
        # Check final results
        assert hasattr(mol, 'topography_spectrum')
        assert_array_almost_equal(mol.topography_spectrum, expected_spectrum)
        assert hasattr(mol, 'unified_coulomb_matrix')
        assert mol.unified_coulomb_matrix.shape == (5, 5)
        assert hasattr(mol, 'fragments')
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_bond_constraints_integration(self, mock_anctrust_class):
        """Test that bond constraints are properly integrated into final matrix."""
        mol = self.create_realistic_molecule()
        
        # Mock optimizer to return coordinates with correct shape
        mock_optimizer = Mock()
        def mock_optimize_side_effect(coords, trajectory_file=None, final_geometry_file=None, verbose=True):
            # Return coordinates with same shape as input
            n_atoms = coords.shape[0]
            optimized_coords = np.random.rand(n_atoms, 3)
            return (True, -100.0, optimized_coords, 25, "Converged")
        
        mock_optimizer.optimize.side_effect = mock_optimize_side_effect
        mock_anctrust_class.return_value = mock_optimizer
        mock_anctrust_class.return_value = mock_optimizer
        
        # Run fragment idealization
        _idealize_fragments(mol)
        
        # Check that bond constraints were applied to unified matrix
        unified_matrix = mol.unified_coulomb_matrix
        
        # O-H bond constraints: distance 0.96 -> value 1/0.96
        expected_oh_value = 1.0 / 0.96
        assert abs(unified_matrix[0, 1] - expected_oh_value) < 1e-10
        assert abs(unified_matrix[1, 0] - expected_oh_value) < 1e-10
        assert abs(unified_matrix[0, 2] - expected_oh_value) < 1e-10
        assert abs(unified_matrix[2, 0] - expected_oh_value) < 1e-10
        
        # C-H bond constraint: distance 1.1 -> value 1/1.1
        expected_ch_value = 1.0 / 1.1
        assert abs(unified_matrix[3, 4] - expected_ch_value) < 1e-10
        assert abs(unified_matrix[4, 3] - expected_ch_value) < 1e-10
    
    def test_performance_with_larger_molecule(self):
        """Test performance considerations with larger molecular systems."""
        mol = Mock()
        mol.n_atoms = 20
        mol.filepath = "/tmp/large_mol.mol"
        mol.write_trj = False
        
        # Create random but reasonable rigidity matrix
        np.random.seed(42)  # For reproducibility
        mol.rigidity_matrix = np.random.rand(20, 20)
        mol.rigidity_matrix = (mol.rigidity_matrix + mol.rigidity_matrix.T) / 2  # Make symmetric
        mol.rigidity_matrix = (mol.rigidity_matrix > 0.7).astype(float) * 0.8  # Sparse connectivity
        np.fill_diagonal(mol.rigidity_matrix, 0.0)
        
        mol.cn = np.random.randint(1, 4, 20)
        mol.bond_constraints = []
        
        # Test that connected components algorithm works efficiently
        adjacency_matrix = (mol.rigidity_matrix > 0.5).astype(int)
        components = _find_connected_components(adjacency_matrix)
        
        # Should complete without issues
        assert isinstance(components, list)
        assert len(components) > 0
        assert all(isinstance(comp, set) for comp in components)
        
        # All atoms should be accounted for
        all_atoms = set()
        for comp in components:
            all_atoms.update(comp)
        assert all_atoms == set(range(20))


class TestTopographyEdgeCases:
    """Test edge cases and error conditions."""
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_empty_fragment(self, mock_anctrust_class):
        """Test handling of empty fragments."""
        mol = Mock()
        mol.neighbors = {}
        mol.cn_matrix = np.zeros((0, 0))
        mol.elements = np.array([])
        mol.atomic_numbers = np.array([])
        mol.priorities = np.array([])
        mol.coordinates = np.array([]).reshape(0, 3)
        mol.masses = np.array([])
        mol.bond_constraints = []
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        mol.filepath = "/tmp/test.mol"
        
        fragment = set()
        
        # Should handle empty fragment gracefully
        try:
            atoms, coulomb_matrix =_idealize_fragment(mol, fragment, fragment_id=0)
            # If successful, should return empty results
            assert len(atoms) == 0
            assert coulomb_matrix.shape == (0, 0)
        except (IndexError, ValueError):
            # Empty fragments may raise errors, which is acceptable
            pass
    
    def test_disconnected_rigidity_matrix(self):
        """Test handling of completely disconnected rigidity matrix."""
        # All isolated atoms
        rigidity_matrix = np.zeros((5, 5))
        
        components = _find_connected_components(rigidity_matrix)
        
        # Should find 5 isolated components
        assert len(components) == 5
        for i, comp in enumerate(components):
            assert comp == {i}
    
    @patch('molbar.topography.topography.MolBarOpt')
    def test_optimization_failure_handling(self, mock_anctrust_class):
        """Test handling of optimization failures."""
        mol = Mock()
        mol.neighbors = {0: [1], 1: [0]}
        mol.cn_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
        mol.elements = np.array(['C', 'C'])
        mol.atomic_numbers = np.array([6, 6])
        mol.coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        mol.masses = np.array([12.0, 12.0])
        mol.priorities = np.array([1, 2])
        mol.metal_atoms = np.array([], dtype=int)
        mol.bond_constraints = []
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        mol.filepath = "/tmp/test.mol"
        mol.fragments = {}  # Initialize fragments dictionary
        
        # Mock optimizer to return non-convergence
        mock_optimizer = Mock()
        mock_optimizer.optimize.return_value = (False, -50.0, np.random.rand(2, 3), 100, "Did not converge")
        mock_anctrust_class.return_value = mock_optimizer
        
        fragment = {0, 1}
        
        # Should handle non-convergence gracefully
        atoms, coulomb_matrix =_idealize_fragment(mol, fragment, fragment_id=0)
        
        # Should still return valid results even with non-convergence
        assert len(atoms) == 2
        assert coulomb_matrix.shape == (2, 2)
        assert hasattr(mol, 'fragments')
        assert mol.fragments[0]['convergence'] is False


if __name__ == "__main__":
    #pytest.main([__file__])
    TestIdealizeFragment().test_adjacent_atoms_inclusion()


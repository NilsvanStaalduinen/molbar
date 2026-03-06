"""
Unit and integration tests for the EnsembleSplitter class.

This module contains comprehensive tests for ensemble splitting functionality
including XYZ file parsing, molecular barcode grouping, enantiomer identification,
and energy calculations.
"""

import numpy as np
import pytest
import tempfile
import os
from unittest.mock import patch, MagicMock

from molbar.utils.ensemble_splitter import EnsembleSplitter


class TestEnsembleSplitterInitialization:
    """Test EnsembleSplitter initialization."""
    
    def test_init_with_filename(self):
        """Test initialization with a valid filename."""
        # Create a temporary XYZ file
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
H 1.0 0.0 0.0
2
Energy: -2.0
C 0.0 0.0 0.0
H 1.1 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            with patch.object(EnsembleSplitter, '_parse_xyz_file') as mock_parse:
                mock_parse.return_value = (
                    np.array([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1.1, 0, 0]]]),
                    np.array([['C', 'H'], ['C', 'H']]),
                    np.array(['Energy: -1.0', 'Energy: -2.0'])
                )
                
                splitter = EnsembleSplitter(filename=temp_filename)
                
                assert splitter.filename == temp_filename
                assert splitter.list_of_coordinates is not None
                assert splitter.list_of_elements is not None
                assert splitter.list_of_comments is not None
                mock_parse.assert_called_once_with(temp_filename)
                
        finally:
            os.unlink(temp_filename)
    
    def test_init_with_coordinates(self):
        """Test initialization with coordinate arrays."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1.1, 0, 0]]])
        elements = np.array([['C', 'H'], ['C', 'H']])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        
        assert splitter.filename is None
        np.testing.assert_array_equal(splitter.list_of_coordinates, coordinates)
        np.testing.assert_array_equal(splitter.list_of_elements, elements)
        assert splitter.list_of_comments is None
    
    def test_init_no_input(self):
        """Test that initialization fails without input."""
        with pytest.raises(ValueError, match="Either a filename or a list of coordinates must be provided"):
            EnsembleSplitter()
    
    def test_init_both_inputs(self):
        """Test that initialization fails with both inputs."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        
        with pytest.raises(ValueError, match="Cannot provide both filename and coordinate arrays"):
            EnsembleSplitter(
                filename="test.xyz",
                list_of_coordinates=coordinates,
                list_of_elements=elements
            )
    
    def test_init_filename_not_string(self):
        """Test that initialization fails with non-string filename."""
        with pytest.raises(TypeError, match="The filename must be a string"):
            EnsembleSplitter(filename=123)
    
    def test_init_filename_not_found(self):
        """Test that initialization fails with non-existent file."""
        with pytest.raises(FileNotFoundError, match="File not found"):
            EnsembleSplitter(filename="nonexistent.xyz")
    
    def test_init_coordinates_without_elements(self):
        """Test that initialization fails with coordinates but no elements."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        
        with pytest.raises(ValueError, match="If coordinates are provided, elements must also be provided"):
            EnsembleSplitter(list_of_coordinates=coordinates)
    
    def test_init_mismatched_arrays(self):
        """Test that initialization fails with mismatched array lengths."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1.1, 0, 0]]])
        elements = np.array([['C', 'H']])  # Only one structure
        
        with pytest.raises(ValueError, match="Coordinate and element arrays must have same length"):
            EnsembleSplitter(
                list_of_coordinates=coordinates,
                list_of_elements=elements
            )
    
    def test_init_wrong_coordinate_type(self):
        """Test that initialization fails with wrong coordinate type."""
        coordinates = [[0, 0, 0], [1, 0, 0]]  # List instead of ndarray
        elements = np.array([['C', 'H']])
        
        with pytest.raises(TypeError, match="Coordinates must be a numpy array"):
            EnsembleSplitter(
                list_of_coordinates=coordinates,
                list_of_elements=elements
            )


class TestXYZFileParsing:
    """Test XYZ file parsing functionality."""
    
    def test_parse_simple_xyz(self):
        """Test parsing a simple XYZ file."""
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
H 1.0 0.0 0.0
2
Energy: -2.0
C 0.0 0.0 0.0
H 1.1 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            coords, elements, comments = splitter._parse_xyz_file(temp_filename)
            
            assert coords.shape == (2, 2, 3)
            assert elements.shape == (2, 2)
            assert comments.shape == (2,)
            
            np.testing.assert_array_equal(coords[0], [[0, 0, 0], [1, 0, 0]])
            np.testing.assert_array_equal(coords[1], [[0, 0, 0], [1.1, 0, 0]])
            np.testing.assert_array_equal(elements[0], ['C', 'H'])
            np.testing.assert_array_equal(elements[1], ['C', 'H'])
            assert comments[0] == "Energy: -1.0"
            assert comments[1] == "Energy: -2.0"
            
        finally:
            os.unlink(temp_filename)
    
    def test_parse_xyz_with_empty_lines(self):
        """Test parsing XYZ file with empty lines."""
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
H 1.0 0.0 0.0

2
Energy: -2.0
C 0.0 0.0 0.0
H 1.1 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            coords, elements, comments = splitter._parse_xyz_file(temp_filename)
            
            assert coords.shape == (2, 2, 3)
            assert len(comments) == 2
            
        finally:
            os.unlink(temp_filename)
    
    def test_parse_xyz_inconsistent_atoms(self):
        """Test parsing XYZ file with inconsistent atom counts."""
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
H 1.0 0.0 0.0
3
Energy: -2.0
C 0.0 0.0 0.0
H 1.1 0.0 0.0
O 2.0 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            
            with pytest.raises(ValueError, match="Inconsistent number of atoms"):
                splitter._parse_xyz_file(temp_filename)
                
        finally:
            os.unlink(temp_filename)
    
    def test_parse_xyz_invalid_coordinates(self):
        """Test parsing XYZ file with invalid coordinates."""
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
H invalid_coord 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            
            with pytest.raises(ValueError, match="Invalid coordinates"):
                splitter._parse_xyz_file(temp_filename)
                
        finally:
            os.unlink(temp_filename)
    
    def test_parse_xyz_truncated_file(self):
        """Test parsing truncated XYZ file."""
        xyz_content = """2
Energy: -1.0
C 0.0 0.0 0.0
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write(xyz_content)
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            
            with pytest.raises(ValueError, match="Unexpected end of file"):
                splitter._parse_xyz_file(temp_filename)
                
        finally:
            os.unlink(temp_filename)
    
    def test_parse_xyz_empty_file(self):
        """Test parsing empty XYZ file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write("")
            temp_filename = f.name
        
        try:
            splitter = EnsembleSplitter.__new__(EnsembleSplitter)
            
            with pytest.raises(ValueError, match="No valid structures found"):
                splitter._parse_xyz_file(temp_filename)
                
        finally:
            os.unlink(temp_filename)


class TestEnsembleSplitting:
    """Test ensemble splitting functionality."""
    
    @pytest.fixture
    def sample_splitter(self):
        """Create a sample EnsembleSplitter for testing."""
        coordinates = np.array([
            [[0, 0, 0], [1, 0, 0]],  # Structure 1
            [[0, 0, 0], [1.1, 0, 0]],  # Structure 2 (similar to 1)
            [[0, 0, 0], [-1, 0, 0]],  # Structure 3 (enantiomer of 1)
        ])
        elements = np.array([
            ['C', 'H'],
            ['C', 'H'],
            ['C', 'H']
        ])
        comments = np.array(['Energy: -1.0', 'Energy: -1.5', 'Energy: -1.2'])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        splitter.list_of_comments = comments
        return splitter
    
    @patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates')
    def test_compute_molbars(self, mock_get_molbars, sample_splitter):
        """Test molecular barcode computation."""
        mock_get_molbars.return_value = np.array(['MB1', 'MB1', 'MB2'])
        
        result = sample_splitter._compute_molbars(threads=2, progress_bar=True, topo=False)
        
        mock_get_molbars.assert_called_once_with(
            sample_splitter.list_of_coordinates,
            sample_splitter.list_of_elements,
            threads=2,
            progress=True,
            mode='mb'
        )
        np.testing.assert_array_equal(result, ['MB1', 'MB1', 'MB2'])
    
    @patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates')
    def test_compute_molbars_topo_mode(self, mock_get_molbars, sample_splitter):
        """Test molecular barcode computation with topology-only mode."""
        mock_get_molbars.return_value = np.array(['TOPO1', 'TOPO1', 'TOPO1'])
        
        result = sample_splitter._compute_molbars(topo=True)
        
        mock_get_molbars.assert_called_once_with(
            sample_splitter.list_of_coordinates,
            sample_splitter.list_of_elements,
            threads=1,
            progress=False,
            mode='topo'
        )
        np.testing.assert_array_equal(result, ['TOPO1', 'TOPO1', 'TOPO1'])
    
    def test_group_by_barcode(self, sample_splitter):
        """Test grouping molecules by barcode."""
        sample_splitter.molbars = np.array(['MB1', 'MB1', 'MB2'])
        sample_splitter.unique_molbars = np.array(['MB1', 'MB2'])
        
        groups = sample_splitter._group_by_barcode()
        
        assert len(groups) == 2
        assert groups[0] == [0, 1]  # MB1 group
        assert groups[1] == [2]     # MB2 group
    
    def test_identify_enantiomers(self, sample_splitter):
        """Test enantiomer identification."""
        # Mock barcodes with topology and chirality parts
        sample_splitter.unique_molbars = np.array([
            'PART1|TOPO1|-1 1',    # Structure 1: topology=TOPO1, chirality=-1 1
            'PART1|TOPO1|1 -1',    # Enantiomer of structure 1: topology=TOPO1, chirality=1 -1 (sorted(-[-1,1]) = sorted([1,-1]) = [-1,1])
            'PART1|TOPO2|1 1'      # Different topology: topology=TOPO2, chirality=1 1
        ])
        
        enantiomer_groups = sample_splitter._identify_enantiomers()
        
        # The algorithm groups enantiomers together and singles separately
        # It should return: [[enantiomer_pair], [single]]
        assert len(enantiomer_groups) == 2
        
        # Check that we have one enantiomer pair and one single
        pair_found = False
        single_found = False
        for group in enantiomer_groups:
            if len(group) == 2:
                pair_found = True
                # Should be indices 0 and 1 (the enantiomers)
                assert sorted(group) == [0, 1]
            elif len(group) == 1:
                single_found = True
                # Should be index 2 (the different topology)
                assert group == [2]
        
        assert pair_found and single_found
    
    def test_identify_enantiomers_no_chirality(self, sample_splitter):
        """Test enantiomer identification with achiral molecules."""
        sample_splitter.unique_molbars = np.array([
            'TOPO1|TOPOA|0',      # No chirality (0), different topography
            'TOPO2|TOPOB|0',      # No chirality (0), different topography  
            'TOPO3|TOPOC|1 2'     # Valid chirality, different topography
        ])
        
        enantiomer_groups = sample_splitter._identify_enantiomers()
        
        # Should treat all as separate molecules
        assert len(enantiomer_groups) == 3
        assert [0] in enantiomer_groups
        assert [1] in enantiomer_groups
        assert [2] in enantiomer_groups
    
    def test_calculate_ensemble_energies(self, sample_splitter):
        """Test energy calculation and sorting."""
        groups = [[0, 1], [2]]  # Two groups
        
        sorted_groups, boltzmann_averages = sample_splitter._calculate_ensemble_energies(groups)
        
        assert len(sorted_groups) == 2
        assert len(boltzmann_averages) == 2
        
        # First group should be sorted by energy (lowest first)
        # Energy: -1.0 and -1.5, so -1.5 should come first
        assert sorted_groups[0][0] == 1  # Index of structure with energy -1.5
        assert sorted_groups[0][1] == 0  # Index of structure with energy -1.0
        
        # Second group has only one structure
        assert sorted_groups[1][0] == 2
    
    def test_calculate_ensemble_energies_no_comments(self, sample_splitter):
        """Test energy calculation without comment lines."""
        sample_splitter.list_of_comments = None
        groups = [[0, 1], [2]]
        
        sorted_groups, boltzmann_averages = sample_splitter._calculate_ensemble_energies(groups)
        
        assert len(sorted_groups) == 2
        assert len(boltzmann_averages) == 2
        assert all(avg == 0.0 for avg in boltzmann_averages)
    
    def test_calculate_ensemble_energies_no_energy_in_comments(self, sample_splitter):
        """Test energy calculation with non-numeric comments."""
        sample_splitter.list_of_comments = np.array(['No energy', 'Also no energy', 'Still none'])
        groups = [[0, 1], [2]]
        
        sorted_groups, boltzmann_averages = sample_splitter._calculate_ensemble_energies(groups)
        
        assert len(sorted_groups) == 2
        assert len(boltzmann_averages) == 2
        # Should fallback to 0.0 when no valid energies found
        assert all(avg == 0.0 for avg in boltzmann_averages)
    
    @patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates')
    def test_split_ensemble_full_workflow(self, mock_get_molbars, sample_splitter):
        """Test complete ensemble splitting workflow."""
        mock_get_molbars.return_value = np.array(['TOPO1|1', 'TOPO1|1', 'TOPO1|-1'])
        
        sample_splitter.split_ensemble(threads=2, show_progress_bar=True, topo=False)
        
        # Check that all necessary attributes are set
        assert sample_splitter.molbars is not None
        assert sample_splitter.unique_molbars is not None
        assert sample_splitter.ordered_grouped_molecules is not None
        assert sample_splitter.file_names is not None
        
        # Should have identified enantiomers
        assert len(sample_splitter.file_names) == 2  # Main ensemble + enantiomer
        assert any('enantiomer' in name for name in sample_splitter.file_names)
    
    @patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates')
    def test_split_ensemble_error_handling(self, mock_get_molbars, sample_splitter):
        """Test error handling in split_ensemble."""
        mock_get_molbars.side_effect = RuntimeError("Molbar calculation failed")
        
        with pytest.raises(RuntimeError, match="Failed to split ensemble"):
            sample_splitter.split_ensemble()


class TestEnsembleOutput:
    """Test ensemble output functionality."""
    
    @pytest.fixture
    def prepared_splitter(self):
        """Create a splitter with completed splitting."""
        coordinates = np.array([
            [[0, 0, 0], [1, 0, 0]],
            [[0, 0, 0], [1.1, 0, 0]]
        ])
        elements = np.array([['C', 'H'], ['C', 'H']])
        comments = np.array(['Energy: -1.0', 'Energy: -1.5'])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        splitter.list_of_comments = comments
        
        # Simulate completed splitting with all required attributes
        splitter.molbars = np.array(['MB1', 'MB2'])
        splitter.unique_molbars = np.array(['MB1', 'MB2'])
        splitter.ordered_grouped_molecules = [[0], [1]]
        splitter.file_names = ['ensemble_1.xyz', 'ensemble_2.xyz']
        
        return splitter
    
    def test_return_ensembles(self, prepared_splitter):
        """Test returning ensemble data."""
        ensembles = prepared_splitter.return_ensembles()
        
        assert len(ensembles) == 2
        assert len(ensembles[0]) == 1  # First ensemble has 1 structure
        assert len(ensembles[1]) == 1  # Second ensemble has 1 structure
        
        # Check structure format: [coordinates, elements, comments]
        structure = ensembles[0][0]
        assert len(structure) == 3
        np.testing.assert_array_equal(structure[0], [[0, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(structure[1], ['C', 'H'])
        assert structure[2] == 'Energy: -1.0'
    
    def test_return_ensembles_no_comments(self, prepared_splitter):
        """Test returning ensembles without comments."""
        prepared_splitter.list_of_comments = None
        
        ensembles = prepared_splitter.return_ensembles()
        
        # Should use empty string for comments
        assert ensembles[0][0][2] == ""
    
    def test_return_ensembles_not_split(self):
        """Test returning ensembles before splitting."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        
        with pytest.raises(RuntimeError, match="Must call split_ensemble"):
            splitter.return_ensembles()
    
    @patch('molbar.utils.ensemble_splitter.Printer')
    def test_print_ensembles(self, mock_printer, prepared_splitter):
        """Test printing ensembles to files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            prepared_splitter.print_ensembles(tmpdir)
            
            # Check that Printer was called for each structure
            assert mock_printer.call_count == 2
            
            # Verify printer arguments
            calls = mock_printer.call_args_list
            assert calls[0][1]['n_atoms'] == 2
            assert calls[0][1]['energy'] == '-1.0'
            assert calls[0][1]['path'].endswith('ensemble_1.xyz')
    
    def test_print_ensembles_not_split(self):
        """Test printing ensembles before splitting."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        
        with pytest.raises(RuntimeError, match="Must call split_ensemble"):
            with tempfile.TemporaryDirectory() as tmpdir:
                splitter.print_ensembles(tmpdir)
    
    def test_print_ensembles_directory_creation(self, prepared_splitter):
        """Test directory creation in print_ensembles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = os.path.join(tmpdir, 'new_subdir')
            
            with patch('molbar.utils.ensemble_splitter.Printer'):
                prepared_splitter.print_ensembles(output_dir)
            
            assert os.path.exists(output_dir)
    
    @patch('os.makedirs')
    def test_print_ensembles_directory_error(self, mock_makedirs, prepared_splitter):
        """Test error handling in directory creation."""
        mock_makedirs.side_effect = OSError("Permission denied")
        
        with pytest.raises(OSError, match="Could not create directory"):
            prepared_splitter.print_ensembles("/invalid/path")
    
    def test_get_statistics(self, prepared_splitter):
        """Test getting ensemble statistics."""
        stats = prepared_splitter.get_statistics()
        
        expected_keys = [
            'total_structures', 'unique_barcodes', 'output_ensembles',
            'enantiomer_pairs', 'ensemble_sizes', 'average_ensemble_size',
            'max_ensemble_size', 'min_ensemble_size'
        ]
        
        for key in expected_keys:
            assert key in stats
        
        assert stats['total_structures'] == 2
        assert stats['output_ensembles'] == 2
        assert stats['enantiomer_pairs'] == 0  # No enantiomer files in this setup
        assert stats['ensemble_sizes'] == [1, 1]
        assert stats['average_ensemble_size'] == 1.0
        assert stats['max_ensemble_size'] == 1
        assert stats['min_ensemble_size'] == 1
    
    def test_get_statistics_with_enantiomers(self, prepared_splitter):
        """Test statistics with enantiomer pairs."""
        prepared_splitter.file_names = ['ensemble_1.xyz', 'ensemble_1_enantiomer.xyz']
        
        stats = prepared_splitter.get_statistics()
        
        assert stats['enantiomer_pairs'] == 1
    
    def test_get_statistics_not_split(self):
        """Test getting statistics before splitting."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        
        with pytest.raises(RuntimeError, match="Must call split_ensemble"):
            splitter.get_statistics()


class TestLegacyMethods:
    """Test backward compatibility methods."""
    
    @pytest.fixture
    def sample_splitter(self):
        """Create a sample EnsembleSplitter for testing."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        
        return EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
    
    def test_legacy_group_molecules_into_ensembles(self, sample_splitter):
        """Test legacy method name."""
        sample_splitter.molbars = np.array(['MB1'])
        sample_splitter.unique_molbars = np.array(['MB1'])
        
        with patch.object(sample_splitter, '_group_by_barcode') as mock_group:
            mock_group.return_value = [[0]]
            
            result = sample_splitter.group_molecules_into_ensembles()
            
            mock_group.assert_called_once()
            assert result == [[0]]
    
    def test_legacy_get_ensemble_energies(self, sample_splitter):
        """Test legacy method name."""
        groups = [[0]]
        
        with patch.object(sample_splitter, '_calculate_ensemble_energies') as mock_calc:
            mock_calc.return_value = ([[0]], [0.0])
            
            result = sample_splitter.get_ensemble_energies(groups)
            
            mock_calc.assert_called_once_with(groups)
            assert result == ([[0]], [0.0])
    
    def test_legacy_order_ensembles(self, sample_splitter):
        """Test legacy method name."""
        with patch.object(sample_splitter, '_identify_enantiomers') as mock_identify:
            mock_identify.return_value = [[0]]
            
            result = sample_splitter.order_ensembles()
            
            mock_identify.assert_called_once()
            assert result == [[0]]
    
    def test_legacy_get_molbars(self, sample_splitter):
        """Test legacy method name."""
        with patch.object(sample_splitter, '_compute_molbars') as mock_compute:
            mock_compute.return_value = np.array(['MB1'])
            
            result = sample_splitter.get_molbars(threads=2, progress_bar=True, topo=True)
            
            mock_compute.assert_called_once_with(2, True, True)
            np.testing.assert_array_equal(result, ['MB1'])
    
    def test_legacy_split_file_ensemble(self, sample_splitter):
        """Test legacy method name."""
        with patch.object(sample_splitter, '_parse_xyz_file') as mock_parse:
            mock_parse.return_value = ('coords', 'elements', 'comments')
            
            result = sample_splitter.split_file_ensemble('test.xyz')
            
            mock_parse.assert_called_once_with('test.xyz')
            assert result == ('coords', 'elements', 'comments')


class TestCommandLineInterface:
    """Test command-line interface functionality."""
    
    @patch('molbar.utils.ensemble_splitter.EnsembleSplitter')
    @patch('sys.argv', ['ensplit', 'test.xyz'])
    def test_main_basic(self, mock_splitter_class):
        """Test basic command-line usage."""
        mock_splitter = MagicMock()
        mock_splitter_class.return_value = mock_splitter
        mock_splitter.get_statistics.return_value = {
            'total_structures': 10,
            'output_ensembles': 3
        }
        
        from molbar.utils.ensemble_splitter import main
        
        with patch('os.path.isfile', return_value=True):
            with patch('sys.exit'):  # Prevent actual exit
                main()
        
        mock_splitter_class.assert_called_once_with(filename='test.xyz')
        mock_splitter.split_ensemble.assert_called_once_with(
            threads=1, show_progress_bar=False, topo=False
        )
        mock_splitter.print_ensembles.assert_called_once()
    
    @patch('molbar.utils.ensemble_splitter.EnsembleSplitter')
    @patch('sys.argv', ['ensplit', 'test.xyz', '-T', '4', '-p', '--topo', '-v'])
    def test_main_with_options(self, mock_splitter_class):
        """Test command-line usage with options."""
        mock_splitter = MagicMock()
        mock_splitter_class.return_value = mock_splitter
        mock_splitter.get_statistics.return_value = {
            'total_structures': 10,
            'unique_barcodes': 5,
            'output_ensembles': 3,
            'enantiomer_pairs': 1,
            'average_ensemble_size': 3.3,
            'min_ensemble_size': 2,
            'max_ensemble_size': 5
        }
        
        from molbar.utils.ensemble_splitter import main
        
        with patch('os.path.isfile', return_value=True):
            with patch('sys.exit'):
                main()
        
        mock_splitter.split_ensemble.assert_called_once_with(
            threads=4, show_progress_bar=True, topo=True
        )
    
    @patch('sys.argv', ['ensplit', 'nonexistent.xyz'])
    def test_main_file_not_found(self):
        """Test command-line with non-existent file."""
        from molbar.utils.ensemble_splitter import main
        
        with patch('os.path.isfile', return_value=False):
            with patch('sys.exit') as mock_exit:
                with patch('sys.stderr'):
                    main()
                mock_exit.assert_called_with(1)
    
    @patch('molbar.utils.ensemble_splitter.EnsembleSplitter')
    @patch('sys.argv', ['ensplit', 'test.xyz'])
    def test_main_processing_error(self, mock_splitter_class):
        """Test command-line error handling."""
        mock_splitter_class.side_effect = RuntimeError("Processing failed")
        
        from molbar.utils.ensemble_splitter import main
        
        with patch('os.path.isfile', return_value=True):
            with patch('sys.exit') as mock_exit:
                with patch('sys.stderr'):
                    main()
                mock_exit.assert_called_with(1)


class TestEnergyCalculations:
    """Test specific energy calculation scenarios."""
    
    def test_boltzmann_average_simple(self):
        """Test Boltzmann average calculation."""
        splitter = EnsembleSplitter.__new__(EnsembleSplitter)
        splitter.list_of_comments = np.array(['-1.0', '-2.0', '-1.5'])
        
        # Test the internal function
        groups = [[0, 1, 2]]
        sorted_groups, boltzmann_averages = splitter._calculate_ensemble_energies(groups)
        
        # Should be sorted by energy (lowest first)
        assert sorted_groups[0][0] == 1  # -2.0
        assert sorted_groups[0][1] == 2  # -1.5  
        assert sorted_groups[0][2] == 0  # -1.0
        
        # Boltzmann average should be reasonable
        assert isinstance(boltzmann_averages[0], float)
        assert boltzmann_averages[0] < -1.0  # Should be dominated by lowest energy
    
    def test_boltzmann_average_with_none_values(self):
        """Test Boltzmann average with missing energies."""
        splitter = EnsembleSplitter.__new__(EnsembleSplitter)
        splitter.list_of_comments = np.array(['no_energy', '-1.0', 'also_no_energy'])
        
        groups = [[0, 1, 2]]
        sorted_groups, boltzmann_averages = splitter._calculate_ensemble_energies(groups)
        
        # Should handle None values gracefully
        # Only structures with valid energies should be included in sorting
        # Structure 1 has energy -1.0, others have None
        assert len(sorted_groups[0]) == 1  # Only the one with valid energy
        assert sorted_groups[0][0] == 1   # Index of structure with -1.0 energy
        assert isinstance(boltzmann_averages[0], float)
    
    def test_is_float_function(self):
        """Test the internal _is_float function."""
        splitter = EnsembleSplitter.__new__(EnsembleSplitter)
        
        # Access the function through the method that uses it
        splitter.list_of_comments = np.array(['1.5', 'not_a_number', '-2.0', 'NaN'])
        groups = [[0, 1, 2, 3]]
        
        sorted_groups, boltzmann_averages = splitter._calculate_ensemble_energies(groups)
        
        # Should extract valid floats and handle invalid ones
        assert len(sorted_groups) == 1
        assert isinstance(boltzmann_averages[0], float)


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""
    
    def test_realistic_ensemble_splitting(self):
        """Test splitting with a realistic molecular ensemble."""
        # Create test data resembling a real ensemble
        n_structures = 6
        n_atoms = 3
        
        coordinates = np.random.randn(n_structures, n_atoms, 3)
        elements = np.array([['C', 'H', 'H']] * n_structures)
        
        # Add energies in comments
        energies = [-10.5, -10.3, -10.7, -10.4, -10.6, -10.2]
        comments = np.array([f"Energy: {e}" for e in energies])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        splitter.list_of_comments = comments
        
        # Mock molbar calculation to return predictable results
        with patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates') as mock_molbars:
            # Two main groups, one with enantiomer
            mock_molbars.return_value = np.array([
                'TOPO1|1 -1',    # Group 1
                'TOPO1|1 -1',    # Group 1
                'TOPO1|-1 1',    # Group 1 enantiomer
                'TOPO2|1 1',     # Group 2
                'TOPO2|1 1',     # Group 2
                'TOPO3|1 0'      # Group 3
            ])
            
            splitter.split_ensemble(threads=1, show_progress_bar=False, topo=False)
            
            # Check results
            stats = splitter.get_statistics()
            
            assert stats['total_structures'] == 6
            assert stats['unique_barcodes'] == 4  # Updated to match actual molbar count
            assert stats['output_ensembles'] >= 3
            assert stats['enantiomer_pairs'] >= 1
            
            # Should have created ensemble files
            assert len(splitter.file_names) >= 3
            assert any('enantiomer' in name for name in splitter.file_names)
    
    def test_large_ensemble_performance(self):
        """Test performance with larger ensemble."""
        # Create larger test ensemble
        n_structures = 100
        n_atoms = 10
        
        coordinates = np.random.randn(n_structures, n_atoms, 3)
        elements = np.array([['C'] * n_atoms] * n_structures)
        comments = np.array([f"Energy: {-10 + 0.1 * i}" for i in range(n_structures)])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        splitter.list_of_comments = comments
        
        # Mock molbar calculation for many structures
        with patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates') as mock_molbars:
            # Create 10 unique barcodes with some repetition
            molbars = []
            for i in range(n_structures):
                barcode_id = i % 10
                molbars.append(f'TOPO{barcode_id}|{barcode_id % 3}')
            mock_molbars.return_value = np.array(molbars)
            
            # This should complete without errors
            splitter.split_ensemble(threads=1, show_progress_bar=False, topo=False)
            
            stats = splitter.get_statistics()
            assert stats['total_structures'] == 100
            assert stats['unique_barcodes'] == 10
            assert stats['output_ensembles'] <= 10  # Should group structures efficiently
    
    def test_edge_case_single_structure(self):
        """Test edge case with single structure."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]])
        elements = np.array([['C', 'H']])
        comments = np.array(['Energy: -1.0'])
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        splitter.list_of_comments = comments
        
        with patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates') as mock_molbars:
            mock_molbars.return_value = np.array(['SINGLE|0'])
            
            splitter.split_ensemble()
            
            stats = splitter.get_statistics()
            assert stats['total_structures'] == 1
            assert stats['unique_barcodes'] == 1
            assert stats['output_ensembles'] == 1
            assert stats['enantiomer_pairs'] == 0
            assert len(splitter.file_names) == 1
    
    def test_all_identical_structures(self):
        """Test case where all structures are identical."""
        coordinates = np.array([[[0, 0, 0], [1, 0, 0]]] * 5)
        elements = np.array([['C', 'H']] * 5)
        
        splitter = EnsembleSplitter(
            list_of_coordinates=coordinates,
            list_of_elements=elements
        )
        
        with patch('molbar.utils.ensemble_splitter.get_molbars_from_coordinates') as mock_molbars:
            mock_molbars.return_value = np.array(['SAME|0'] * 5)
            
            splitter.split_ensemble()
            
            stats = splitter.get_statistics()
            assert stats['total_structures'] == 5
            assert stats['unique_barcodes'] == 1
            assert stats['output_ensembles'] == 1
            assert stats['ensemble_sizes'] == [5]
            assert len(splitter.file_names) == 1

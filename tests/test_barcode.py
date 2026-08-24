"""
Comprehensive tests for the molbar.barcode module.

This module tests all the main barcode calculation functions including:
- Single and multiple molecule processing from coordinates
- Single and multiple file processing
- Error handling and validation
- Edge cases and performance
"""

import os
import sys
import pytest
import tempfile
import shutil
import numpy as np
from unittest.mock import patch, ANY

# Add the molbar package to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.barcode import (
    get_molbar_from_coordinates,
    get_molbars_from_coordinates,
    get_molbar_from_file,
    get_molbars_from_files,
    BarcodeError,
    InvalidInputError,
    CalculationError,
    _validate_coordinate_inputs,
    _validate_file_inputs
)


class TestBarcodeExceptions:
    """Test custom exception classes."""
    
    def test_barcode_error_inheritance(self):
        """Test that BarcodeError inherits from Exception."""
        error = BarcodeError("test message")
        assert isinstance(error, Exception)
        assert str(error) == "test message"
    
    def test_invalid_input_error_inheritance(self):
        """Test that InvalidInputError inherits from BarcodeError."""
        error = InvalidInputError("invalid input")
        assert isinstance(error, BarcodeError)
        assert isinstance(error, Exception)
        assert str(error) == "invalid input"
    
    def test_calculation_error_inheritance(self):
        """Test that CalculationError inherits from BarcodeError."""
        error = CalculationError("calculation failed")
        assert isinstance(error, BarcodeError)
        assert isinstance(error, Exception)
        assert str(error) == "calculation failed"


class TestValidationFunctions:
    """Test input validation functions."""
    
    def test_validate_coordinate_inputs_valid(self):
        """Test coordinate validation with valid inputs."""
        coords = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
        elements = [['H', 'H']]
        charges = 0
        constraints = None
        threads = 1
        mode = "mb"
        
        # Should not raise any exception
        _validate_coordinate_inputs(coords, elements, charges, constraints, threads, mode)
    
    def test_validate_coordinate_inputs_empty_coords(self):
        """Test coordinate validation with empty coordinates."""
        with pytest.raises(InvalidInputError, match="Number of element arrays .* must match number of coordinate arrays"):
            _validate_coordinate_inputs([], [['H']], 0, None, 1, "mb")
    
    def test_validate_coordinate_inputs_empty_elements(self):
        """Test coordinate validation with empty elements."""
        coords = [[[0.0, 0.0, 0.0]]]
        with pytest.raises(InvalidInputError, match="Number of element arrays .* must match number of coordinate arrays"):
            _validate_coordinate_inputs(coords, [], 0, None, 1, "mb")
    
    def test_validate_coordinate_inputs_mismatched_lengths(self):
        """Test coordinate validation with mismatched coordinate/element lengths."""
        coords = [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]
        elements = [['H']]
        
        with pytest.raises(InvalidInputError, match="must match number of coordinate arrays"):
            _validate_coordinate_inputs(coords, elements, 0, None, 1, "mb")
    
    def test_validate_coordinate_inputs_mismatched_multiplicities(self):
        """A short multiplicity list must be rejected, not silently truncated."""
        coords = [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]]
        elements = [['H'], ['H'], ['H']]

        with pytest.raises(InvalidInputError, match="Number of multiplicities .* must match number of molecules"):
            _validate_coordinate_inputs(coords, elements, 0, None, 1, "mb", [1, 1])

    def test_validate_coordinate_inputs_matching_multiplicities(self):
        """A multiplicity list of the right length is accepted."""
        coords = [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]
        elements = [['H'], ['H']]

        _validate_coordinate_inputs(coords, elements, 0, None, 1, "mb", [1, 3])

    def test_validate_coordinate_inputs_scalar_multiplicity(self):
        """A scalar multiplicity applies to every molecule and is not length checked."""
        coords = [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]
        elements = [['H'], ['H']]

        _validate_coordinate_inputs(coords, elements, 0, None, 1, "mb", 1)

    def test_validate_file_inputs_mismatched_multiplicities(self):
        """Same guard on the file-based entry point."""
        with pytest.raises(InvalidInputError, match="Number of multiplicities .* must match number of files"):
            _validate_file_inputs(["a.xyz", "b.xyz", "c.xyz"], 0, None, 1, "mb", [1, 1])

    def test_validate_file_inputs_matching_multiplicities(self):
        """A multiplicity list of the right length is accepted."""
        _validate_file_inputs(["a.xyz", "b.xyz"], 0, None, 1, "mb", [1, 3])

    def test_validate_coordinate_inputs_invalid_threads(self):
        """Test coordinate validation with invalid thread count."""
        coords = [[[0.0, 0.0, 0.0]]]
        elements = [['H']]
        
        with pytest.raises(InvalidInputError, match="Number of threads must be at least 1"):
            _validate_coordinate_inputs(coords, elements, 0, None, 0, "mb")
    
    def test_validate_coordinate_inputs_invalid_mode(self):
        """Test coordinate validation with invalid mode."""
        coords = [[[0.0, 0.0, 0.0]]]
        elements = [['H']]
        
        with pytest.raises(InvalidInputError, match="Invalid mode 'invalid'"):
            _validate_coordinate_inputs(coords, elements, 0, None, 1, "invalid")
    
    def test_validate_file_inputs_valid(self):
        """Test file validation with valid inputs."""
        files = ['file1.xyz', 'file2.xyz']
        charges = 0
        constraints = None
        threads = 1
        mode = "mb"
        
        # Should not raise any exception
        _validate_file_inputs(files, charges, constraints, threads, mode)
    
    def test_validate_file_inputs_empty_files(self):
        """Test file validation with empty file list."""
        with pytest.raises(InvalidInputError, match="No files provided"):
            _validate_file_inputs([], 0, None, 1, "mb")


class TestGetMolbarFromCoordinates:
    """Test single molecule coordinate-based barcode calculation."""
    
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbar_from_coordinates_basic(self, mock_calc):
        """Test basic coordinate-based barcode calculation."""
        # Setup mock
        mock_calc.return_value = "test_barcode_123"
        
        # Test data
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['H', 'H']
        
        # Call function
        result = get_molbar_from_coordinates(coords, elements)
        
        # Verify
        assert result == "test_barcode_123"
        
        # Use ANY for numpy array comparison since mock comparison with arrays is problematic
        mock_calc.assert_called_once_with(
            coordinates=ANY,
            elements=elements,
            total_charge=0,
            multiplicity=1,
            steric_thrs=0.75,
            electronic_thrs=0.66,
            single_constraint=None,
            debug=False,
            timing=False,
            mode="mb",
            write_trj=False
        )
        
        # Verify the coordinates are correct by checking the actual call
        actual_call = mock_calc.call_args
        actual_coords = actual_call.kwargs['coordinates']
        expected_coords = np.array(coords)
        np.testing.assert_array_equal(actual_coords, expected_coords)
    
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbar_from_coordinates_with_data(self, mock_calc):
        """Test coordinate-based calculation with return_data=True."""
        # Setup mock
        mock_calc.return_value = ("barcode", {"energy": -1.0})
        
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['H', 'H']
        
        result = get_molbar_from_coordinates(coords, elements, return_data=True)
        
        assert result == ("barcode", {"energy": -1.0})
        
        # Use ANY for numpy array comparison since mock comparison with arrays is problematic
        mock_calc.assert_called_once_with(
            coordinates=ANY,
            elements=elements,
            total_charge=0,
            multiplicity=1,
            steric_thrs=0.75,
            electronic_thrs=0.66,
            single_constraint=None,
            debug=True,
            timing=False,
            mode="mb",
            write_trj=False
        )
        
        # Verify the coordinates are correct by checking the actual call
        actual_call = mock_calc.call_args
        actual_coords = actual_call.kwargs['coordinates']
        expected_coords = np.array(coords)
        np.testing.assert_array_equal(actual_coords, expected_coords)
    
    def test_get_molbar_from_coordinates_empty_coords(self):
        """Test with empty coordinates."""
        with pytest.raises(CalculationError, match="Coordinates must be a two-dimensional array"):
            get_molbar_from_coordinates([], ['H'])
    
    def test_get_molbar_from_coordinates_empty_elements(self):
        """Test with empty elements."""
        coords = [[0.0, 0.0, 0.0]]
        with pytest.raises(CalculationError, match="Number of coordinates .* must match number of elements"):
            get_molbar_from_coordinates(coords, [])
    
    def test_get_molbar_from_coordinates_mismatched_lengths(self):
        """Test with mismatched coordinate and element lengths."""
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['H']
        
        with pytest.raises(CalculationError, match="must match number of elements"):
            get_molbar_from_coordinates(coords, elements)
    
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbar_from_coordinates_calculation_error(self, mock_calc):
        """Test handling of calculation errors."""
        mock_calc.side_effect = Exception("Calculation failed")
        
        coords = [[0.0, 0.0, 0.0]]
        elements = ['H']
        
        with pytest.raises(CalculationError, match="Barcode calculation failed"):
            get_molbar_from_coordinates(coords, elements)


class TestGetMolbarsFromCoordinates:
    """Test multiple molecule coordinate-based barcode calculation."""
    
    @patch('molbar.barcode.Parallel')
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbars_from_coordinates_basic(self, mock_calc, mock_parallel):
        """Test basic multiple coordinate calculation."""
        # Mock Parallel to directly return our expected results
        mock_parallel.return_value.return_value = ["barcode1", "barcode2"]
        
        coords = [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        ]
        elements = [['H', 'H'], ['H', 'H']]
        
        result = get_molbars_from_coordinates(coords, elements)
        
        # The result should be what the mocked Parallel returns
        assert result == ["barcode1", "barcode2"]
    
    @patch('molbar.barcode.Parallel')
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbars_from_coordinates_with_charges(self, mock_calc, mock_parallel):
        """Test with different charges for each molecule."""
        # Mock Parallel to directly return our expected results
        mock_parallel.return_value.return_value = ["barcode1", "barcode2"]
        
        coords = [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]
        elements = [['H'], ['H']]
        charges = [0, 1]
        
        result = get_molbars_from_coordinates(coords, elements, total_charges=charges)
        assert result == ["barcode1", "barcode2"]
    
    def test_get_molbars_from_coordinates_validation_error(self):
        """Test validation error handling."""
        coords = [[[0.0, 0.0, 0.0]]]
        elements = []  # Empty elements should cause validation error
        
        with pytest.raises(CalculationError):
            get_molbars_from_coordinates(coords, elements)


class TestGetMolbarFromFile:
    """Test single file-based barcode calculation."""
    
    @patch('molbar.barcode._run_molbar_calculation')
    @patch('molbar.barcode.os.path.exists')
    @patch('molbar.barcode.os.path.isfile')
    def test_get_molbar_from_file_basic(self, mock_isfile, mock_exists, mock_calc):
        """Test basic file-based barcode calculation."""
        # Setup mocks
        mock_exists.return_value = True
        mock_isfile.return_value = True
        mock_calc.return_value = "test_barcode_file"
        
        result = get_molbar_from_file("test.xyz")
        
        assert result == "test_barcode_file"
        mock_calc.assert_called_once_with(
            file="test.xyz",
            total_charge=0,
            multiplicity=1,
            steric_thrs=0.75,
            electronic_thrs=0.66,
            single_constraint=None,
            debug=False,
            timing=False,
            mode="mb",
            write_trj=False
        )
    
    def test_get_molbar_from_file_empty_path(self):
        """Test with empty file path."""
        with pytest.raises(CalculationError, match="No file path provided"):
            get_molbar_from_file("")
    
    @patch('molbar.barcode.os.path.exists')
    def test_get_molbar_from_file_not_found(self, mock_exists):
        """Test with non-existent file."""
        mock_exists.return_value = False
        
        with pytest.raises(CalculationError, match="Input file not found"):
            get_molbar_from_file("nonexistent.xyz")
    
    @patch('molbar.barcode.os.path.exists')
    @patch('molbar.barcode.os.path.isfile')
    def test_get_molbar_from_file_not_a_file(self, mock_isfile, mock_exists):
        """Test with path that exists but is not a file."""
        mock_exists.return_value = True
        mock_isfile.return_value = False
        
        with pytest.raises(CalculationError, match="Path is not a file"):
            get_molbar_from_file("directory")


class TestGetMolbarsFromFiles:
    """Test multiple file-based barcode calculation."""
    
    @patch('molbar.barcode.Parallel')
    @patch('molbar.barcode.os.path.exists')
    @patch('molbar.barcode._run_molbar_calculation')
    def test_get_molbars_from_files_basic(self, mock_calc, mock_exists, mock_parallel):
        """Test basic multiple file calculation."""
        mock_exists.return_value = True
        mock_parallel.return_value.return_value = ["barcode1", "barcode2"]
        
        files = ["file1.xyz", "file2.xyz"]
        
        result = get_molbars_from_files(files)
        assert result == ["barcode1", "barcode2"]
    
    @patch('molbar.barcode.os.path.exists')
    def test_get_molbars_from_files_file_not_found(self, mock_exists):
        """Test with non-existent file in list."""
        mock_exists.side_effect = [True, False]  # First exists, second doesn't
        
        files = ["exists.xyz", "not_exists.xyz"]
        
        with pytest.raises(CalculationError):
            get_molbars_from_files(files)
    
    def test_get_molbars_from_files_empty_list(self):
        """Test with empty file list."""
        with pytest.raises(CalculationError):
            get_molbars_from_files([])


class TestIntegration:
    """Integration tests with temporary files."""
    
    def setup_method(self):
        """Set up temporary directory and files for testing."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a simple XYZ file content
        self.xyz_content = """2
Test molecule H2
H 0.0 0.0 0.0
H 1.0 0.0 0.0
"""
        
        # Create test files
        self.test_file1 = os.path.join(self.temp_dir, "test1.xyz")
        self.test_file2 = os.path.join(self.temp_dir, "test2.xyz")
        
        with open(self.test_file1, 'w') as f:
            f.write(self.xyz_content)
        with open(self.test_file2, 'w') as f:
            f.write(self.xyz_content)
    
    def teardown_method(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
    
    @patch('molbar.barcode.Parallel')
    @patch('molbar.barcode._run_molbar_calculation')
    def test_file_processing_integration(self, mock_calc, mock_parallel):
        """Integration test for file processing."""
        mock_calc.return_value = "integration_test_barcode"
        mock_parallel.return_value.return_value = ["barcode1", "barcode2"]
        
        # Test single file
        result = get_molbar_from_file(self.test_file1)
        assert result == "integration_test_barcode"
        
        # Test multiple files
        results = get_molbars_from_files([self.test_file1, self.test_file2])
        assert results == ["barcode1", "barcode2"]


class TestPerformanceAndEdgeCases:
    """Test performance considerations and edge cases."""
    
    @patch('molbar.barcode._run_molbar_calculation')
    def test_large_molecule_coordinates(self, mock_calc):
        """Test with large molecule coordinates."""
        mock_calc.return_value = "large_molecule_barcode"
        
        # Create coordinates for a large molecule (100 atoms)
        coords = [[float(i), float(i+1), float(i+2)] for i in range(100)]
        elements = ['C'] * 100
        
        result = get_molbar_from_coordinates(coords, elements)
        assert result == "large_molecule_barcode"
    
    @patch('molbar.barcode.Parallel')
    @patch('molbar.barcode._run_molbar_calculation')
    def test_multithreading_parameter(self, mock_calc, mock_parallel):
        """Test multithreading parameter handling."""
        mock_parallel.return_value.return_value = ["barcode"] * 4
        
        coords = [[[0.0, 0.0, 0.0]]] * 4
        elements = [['H']] * 4
        
        get_molbars_from_coordinates(coords, elements, threads=4)
        
        # Verify Parallel was called with correct n_jobs
        mock_parallel.assert_called_with(n_jobs=4)
    
    def test_mode_parameter_validation(self):
        """Test all valid mode parameters."""
        coords = [[0.0, 0.0, 0.0]]
        elements = ['H']
        
        valid_modes = ["mb", "topo"]
        
        for mode in valid_modes:
            with patch('molbar.barcode._run_molbar_calculation') as mock_calc:
                mock_calc.return_value = f"barcode_{mode}"
                result = get_molbar_from_coordinates(coords, elements, mode=mode)
                assert result == f"barcode_{mode}"


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])

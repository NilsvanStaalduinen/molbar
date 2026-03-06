"""
Unit tests for molbar.barcodes.run_calc module.

This module tests all the enhanced functionality in run_calc.py including:
- Element data loading from config with fallback
- Input validation and processing
- Constraint handling
- Molecular barcode calculation execution
- Error handling and logging
"""

import pytest
import numpy as np
from unittest.mock import patch

from molbar.barcodes.run_calc import (
    _load_element_data,
    _process_single_constraint,
    _validate_coordinates,
    _validate_elements,
    _process_input,
    _run_molbar_calculation
)


class TestElementDataLoading:
    """Test suite for element data loading functionality."""
    
    def setup_method(self):
        """Reset cache before each test."""
        import molbar.barcodes.run_calc as run_calc
        run_calc._ELEMENT_DATA_CACHE = None
    
    def test_load_element_data_from_config_success(self):
        """Test successful loading of element data from config."""
        with patch('molbar.barcodes.run_calc.config') as mock_config:
            mock_config.get_element_symbols.return_value = ['H', 'He', 'Li', 'Be', 'B']
            
            elements = _load_element_data()
            
            assert elements == ['H', 'He', 'Li', 'Be', 'B']
            mock_config.get_element_symbols.assert_called_once()
    
    def test_load_element_data_caching(self):
        """Test that element data is cached to avoid repeated config calls."""
        with patch('molbar.barcodes.run_calc.config') as mock_config:
            mock_config.get_element_symbols.return_value = ['H', 'He', 'Li']
            
            # First call
            elements1 = _load_element_data()
            # Second call should use cache
            elements2 = _load_element_data()
            
            assert elements1 == elements2
            # Config should only be called once due to caching
            mock_config.get_element_symbols.assert_called_once()
    
    def test_load_element_data_config_failure_fallback(self):
        """Test fallback to hardcoded data when config loading fails."""
        with patch('molbar.barcodes.run_calc.config') as mock_config:
            mock_config.get_element_symbols.side_effect = Exception("Config error")
            
            with patch('molbar.barcodes.run_calc.logger') as mock_logger:
                elements = _load_element_data()
                
                # Should get fallback hardcoded data
                assert len(elements) == 118  # Full periodic table
                assert elements[0] == 'H'
                assert elements[1] == 'He'
                assert elements[-1] == 'Og'
                
                # Should log error and warning
                mock_logger.error.assert_called_once()
                mock_logger.warning.assert_called_once()
    
    def test_load_element_data_returns_full_periodic_table(self):
        """Test that fallback data includes complete periodic table."""
        with patch('molbar.barcodes.run_calc.config') as mock_config:
            mock_config.get_element_symbols.side_effect = Exception("Config error")
            
            elements = _load_element_data()
            
            # Check key elements are present
            assert 'H' in elements
            assert 'C' in elements
            assert 'N' in elements
            assert 'O' in elements
            assert 'Fe' in elements
            assert 'Au' in elements
            assert 'Og' in elements  # Last element
            
            # Should have 118 elements (full periodic table)
            assert len(elements) == 118


class TestConstraintProcessing:
    """Test suite for constraint processing functionality."""
    
    def test_process_single_constraint_none(self):
        """Test processing when no constraints are provided."""
        result = _process_single_constraint(None)
        assert result == {}
        
        result = _process_single_constraint()
        assert result == {}
    
    def test_process_single_constraint_empty_string(self):
        """Test processing with empty string constraint."""
        result = _process_single_constraint("")
        assert result == {}
        
        # Empty/whitespace strings should be treated as no constraints
        result = _process_single_constraint("   ")  
        assert result == {}
    
    def test_process_single_constraint_dict(self):
        """Test processing with dictionary constraint."""
        constraint_dict = {'dihedrals': [[1, 2, 3, 4]], 'angles': [[1, 2, 3]]}
        result = _process_single_constraint(constraint_dict)
        assert result == constraint_dict
    

    def test_process_single_constraint_invalid_type(self):
        """Test error handling for invalid constraint types."""
        with pytest.raises(ValueError, match="Invalid constraint type"):
            _process_single_constraint(123)  # Invalid type
        
        with pytest.raises(ValueError, match="Invalid constraint type"):
            _process_single_constraint(['invalid', 'list'])


class TestCoordinateValidation:
    """Test suite for coordinate validation functionality."""
    
    def test_validate_coordinates_numpy_array_valid(self):
        """Test validation of valid numpy array coordinates."""
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        _validate_coordinates(coords)  # Should not raise
    
    def test_validate_coordinates_list_valid(self):
        """Test validation of valid list coordinates."""
        coords = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [-1.0, 2.5, 3.7]]
        _validate_coordinates(coords)  # Should not raise
    
    def test_validate_coordinates_none(self):
        """Test validation with None coordinates."""
        with pytest.raises(ValueError, match="Coordinates cannot be None"):
            _validate_coordinates(None)
    
    def test_validate_coordinates_empty_array(self):
        """Test validation with empty coordinate array."""
        with pytest.raises(ValueError, match="Coordinates array cannot be empty"):
            _validate_coordinates(np.array([]).reshape(0, 3))
    
    def test_validate_coordinates_empty_list(self):
        """Test validation with empty coordinate list."""
        with pytest.raises(ValueError, match="Coordinates list cannot be empty"):
            _validate_coordinates([])
    
    def test_validate_coordinates_wrong_dimensions_array(self):
        """Test validation with wrong dimensional numpy array."""
        # 1D array
        with pytest.raises(ValueError, match="Coordinates array must be 2D"):
            _validate_coordinates(np.array([1, 2, 3]))
        
        # 3D array
        with pytest.raises(ValueError, match="Coordinates array must be 2D"):
            _validate_coordinates(np.array([[[1, 2, 3]]]))
        
        # Wrong number of columns
        with pytest.raises(ValueError, match="Coordinates must have 3 dimensions"):
            _validate_coordinates(np.array([[1, 2], [3, 4]]))  # Only 2 columns
    
    def test_validate_coordinates_wrong_dimensions_list(self):
        """Test validation with wrong dimensional list coordinates."""
        # Missing z coordinate
        with pytest.raises(ValueError, match="Coordinate 0 must have exactly 3 dimensions"):
            _validate_coordinates([[1.0, 2.0]])
        
        # Too many coordinates
        with pytest.raises(ValueError, match="Coordinate 1 must have exactly 3 dimensions"):
            _validate_coordinates([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]])
    
    def test_validate_coordinates_non_numeric_values(self):
        """Test validation with non-numeric coordinate values."""
        with pytest.raises(ValueError, match="Coordinate 0 contains non-numeric values"):
            _validate_coordinates([["a", "b", "c"]])
        
        with pytest.raises(ValueError, match="Coordinate 1 contains non-numeric values"):
            _validate_coordinates([[1.0, 2.0, 3.0], [None, 2.0, 3.0]])
    
    def test_validate_coordinates_invalid_coordinate_type(self):
        """Test validation with invalid coordinate item types."""
        with pytest.raises(ValueError, match="Coordinate 0 must be a list, Tuple, or array"):
            _validate_coordinates([1.0])  # Not a list/tuple/array
        
        with pytest.raises(ValueError, match="Invalid coordinate type"):
            _validate_coordinates("not_a_list")
    
    def test_validate_coordinates_mixed_types(self):
        """Test validation with mixed valid coordinate types."""
        coords = [
            [1.0, 2.0, 3.0],           # list
            (4.0, 5.0, 6.0),           # tuple
            np.array([7.0, 8.0, 9.0])  # numpy array
        ]
        _validate_coordinates(coords)  # Should not raise


class TestElementValidation:
    """Test suite for element validation functionality."""
    
    def setup_method(self):
        """Set up test data."""
        self.valid_elements = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne']
        self.coordinates = [[i, i, i] for i in range(5)]  # 5 coordinate sets
    
    def test_validate_elements_valid_symbols(self):
        """Test validation with valid element symbols."""
        elements = ['H', 'C', 'N', 'O', 'F']
        _validate_elements(elements, self.coordinates, self.valid_elements)  # Should not raise
    
    def test_validate_elements_valid_atomic_numbers(self):
        """Test validation with valid atomic numbers."""
        elements = [1, 6, 7, 8, 9]  # H, C, N, O, F
        _validate_elements(elements, self.coordinates, self.valid_elements)  # Should not raise
    
    def test_validate_elements_mixed_valid(self):
        """Test validation with mix of symbols and atomic numbers."""
        elements = ['H', 6, 'N', 8, 'F']  # Mixed but all valid
        _validate_elements(elements, self.coordinates, self.valid_elements)  # Should not raise
    
    def test_validate_elements_none(self):
        """Test validation with None elements."""
        with pytest.raises(ValueError, match="Elements cannot be None"):
            _validate_elements(None, self.coordinates, self.valid_elements)
    
    def test_validate_elements_empty_list(self):
        """Test validation with empty element list."""
        with pytest.raises(ValueError, match="Elements list cannot be empty"):
            _validate_elements([], self.coordinates, self.valid_elements)
    
    def test_validate_elements_length_mismatch(self):
        """Test validation when element count doesn't match coordinates."""
        elements = ['H', 'C', 'N']  # Only 3 elements
        coords = [[i, i, i] for i in range(5)]  # 5 coordinates
        
        with pytest.raises(ValueError, match="Number of elements .* must match number of coordinates"):
            _validate_elements(elements, coords, self.valid_elements)
    
    def test_validate_elements_invalid_symbols(self):
        """Test validation with invalid element symbols."""
        elements = ['H', 'X', 'Y', 'C', 'Z']  # X, Y, Z are invalid
        
        with pytest.raises(ValueError, match="Invalid elements found"):
            _validate_elements(elements, self.coordinates, self.valid_elements)
    
    def test_validate_elements_invalid_atomic_numbers(self):
        """Test validation with invalid atomic numbers."""
        elements = [1, 0, 119, 6, -1]  # 0, 119, -1 are invalid
        
        with pytest.raises(ValueError, match="Invalid elements found"):
            _validate_elements(elements, self.coordinates, self.valid_elements)
    
    def test_validate_elements_error_details_limited(self):
        """Test that error messages are limited to first 5 invalid elements."""
        elements = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7']  # 7 invalid elements
        coords = [[i, i, i] for i in range(7)]
        
        with pytest.raises(ValueError, match=r".*and 2 more"):
            _validate_elements(elements, coords, self.valid_elements)
    
    def test_validate_elements_boundary_atomic_numbers(self):
        """Test validation with boundary atomic numbers."""
        # Valid boundaries
        elements = [1, 118]  # H and Og
        coords = [[0, 0, 0], [1, 1, 1]]
        _validate_elements(elements, coords, ['H'] + ['Og'])  # Should not raise
        
        # Invalid boundaries
        elements = [0, 119]  # Invalid atomic numbers
        with pytest.raises(ValueError, match="Invalid elements found"):
            _validate_elements(elements, coords, self.valid_elements)


class TestInputProcessing:
    """Test suite for input processing functionality."""
    
    def setup_method(self):
        """Set up test data."""
        self.valid_coords = [[0, 0, 0], [1, 1, 1]]
        self.valid_elements = ['H', 'He']
        
        # Mock element data loading
        patcher = patch('molbar.barcodes.run_calc._load_element_data')
        self.mock_load_elements = patcher.start()
        self.mock_load_elements.return_value = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O']
        self.addCleanup(patcher.stop)
    
    def addCleanup(self, func):
        """Helper for cleanup in setup_method."""
        if not hasattr(self, '_cleanups'):
            self._cleanups = []
        self._cleanups.append(func)
    
    def teardown_method(self):
        """Clean up after each test."""
        if hasattr(self, '_cleanups'):
            for cleanup in self._cleanups:
                cleanup()
    
    def test_process_input_file_mode(self):
        """Test processing file-based input."""
        constraints, from_file = _process_input(file="molecule.xyz")
        
        assert from_file is True
        assert isinstance(constraints, dict)
    
    def test_process_input_coordinate_mode(self):
        """Test processing coordinate-based input."""
        constraints, from_file = _process_input(
            coordinates=self.valid_coords,
            elements=self.valid_elements
        )
        
        assert from_file is False
        assert isinstance(constraints, dict)
    
    def test_process_input_with_constraints(self):
        """Test processing input with constraints."""
        constraint_dict = {'dihedrals': [[1, 2, 3, 4]]}
        
        constraints, from_file = _process_input(
            file="molecule.xyz",
            single_constraint=constraint_dict
        )
        
        assert from_file is True
        assert constraints == constraint_dict
    
    def test_process_input_conflicting_modes(self):
        """Test error when both file and coordinates are provided."""
        with pytest.raises(ValueError, match="Conflicting input modes"):
            _process_input(
                file="molecule.xyz",
                coordinates=self.valid_coords,
                elements=self.valid_elements
            )
    
    def test_process_input_no_input(self):
        """Test error when no input is provided."""
        with pytest.raises(ValueError, match="No input provided"):
            _process_input()
    
    def test_process_input_invalid_file_type(self):
        """Test error with invalid file path type."""
        with pytest.raises(ValueError, match="File path must be a string"):
            _process_input(file=123)
    
    def test_process_input_empty_file_path(self):
        """Test error with empty file path."""
        with pytest.raises(ValueError, match="File path cannot be empty"):
            _process_input(file="")
        
        with pytest.raises(ValueError, match="File path cannot be empty"):
            _process_input(file="   ")  # Whitespace only
    
    def test_process_input_coordinates_without_elements(self):
        """Test error when coordinates provided without elements."""
        with pytest.raises(ValueError, match="Elements must be provided when using coordinates"):
            _process_input(coordinates=self.valid_coords)
    
    def test_process_input_invalid_coordinates(self):
        """Test error handling for invalid coordinates."""
        # When coordinates is None but elements is provided, it should trigger validation
        with pytest.raises(ValueError, match="No input provided"):
            _process_input(coordinates=None, elements=self.valid_elements)
    
    def test_process_input_invalid_elements(self):
        """Test error handling for invalid elements."""
        with pytest.raises(ValueError, match="Invalid elements found"):
            _process_input(
                coordinates=self.valid_coords,
                elements=['Invalid', 'Elements']
            )


class TestMolbarCalculation:
    """Test suite for molecular barcode calculation execution."""
    
    def setup_method(self):
        """Set up test environment."""
        # Mock dependencies
        self.mock_get_molbar = patch('molbar.barcodes.run_calc.get_molbar').start()
        self.mock_process_input = patch('molbar.barcodes.run_calc._process_input').start()
        self.mock_get_debug_path = patch('molbar.barcodes.run_calc._get_debug_path').start()
        self.mock_print_debug_data = patch('molbar.barcodes.run_calc._print_debug_data').start()
        
        # Set up default return values
        self.mock_process_input.return_value = ({}, True)  # constraints, from_file
        self.mock_get_molbar.return_value = ("test_barcode", {"debug": "data"})
        self.mock_get_debug_path.return_value = "./debug"
        
        self.addCleanup(patch.stopall)
    
    def addCleanup(self, func):
        """Helper for cleanup in setup_method."""
        if not hasattr(self, '_cleanups'):
            self._cleanups = []
        self._cleanups.append(func)
    
    def teardown_method(self):
        """Clean up after each test."""
        if hasattr(self, '_cleanups'):
            for cleanup in self._cleanups:
                cleanup()
    
    def test_run_molbar_calculation_basic(self):
        """Test basic molecular barcode calculation."""
        result = _run_molbar_calculation(file="molecule.xyz")
        
        assert result == "test_barcode"
        self.mock_get_molbar.assert_called_once()
    
    def test_run_molbar_calculation_with_debug(self):
        """Test calculation with debug output."""
        barcode, debug_data = _run_molbar_calculation(file="molecule.xyz", debug=True)
        
        assert barcode == "test_barcode"
        assert debug_data == {"debug": "data"}
    
    def test_run_molbar_calculation_coordinate_input(self):
        """Test calculation with coordinate input."""
        coords = [[0, 0, 0], [1, 1, 1]]
        elements = ['H', 'He']
        
        self.mock_process_input.return_value = ({}, False)  # from_file=False
        
        result = _run_molbar_calculation(coordinates=coords, elements=elements)
        
        assert result == "test_barcode"
        self.mock_get_molbar.assert_called_once()
    
    def test_run_molbar_calculation_with_all_options(self):
        """Test calculation with all optional parameters."""
        result = _run_molbar_calculation(
            file="molecule.xyz",
            total_charge=1,
            single_constraint={'dihedrals': [[1, 2, 3, 4]]},
            debug=False,
            mode="tb",
            timing=True,
            write_trj=True
        )
        
        assert result == "test_barcode"
        
        # Verify get_molbar was called with correct parameters
        call_args = self.mock_get_molbar.call_args
        assert call_args[1]['mode'] == "tb"
        assert call_args[1]['write_trj'] is True
    
    
    def test_run_molbar_calculation_timing_output(self, capsys):
        """Test timing output to stderr."""
        _run_molbar_calculation(file="molecule.xyz", timing=True)
        
        captured = capsys.readouterr()
        assert "Duration [s]:" in captured.err
    
    def test_run_molbar_calculation_debug_file_output(self):
        """Test debug data output to file."""
        _run_molbar_calculation(file="molecule.xyz", debug=True)
        
        self.mock_get_debug_path.assert_called_once_with("molecule.xyz")
        self.mock_print_debug_data.assert_called_once()
    
    def test_run_molbar_calculation_debug_file_error_handling(self):
        """Test error handling when debug file writing fails."""
        self.mock_print_debug_data.side_effect = IOError("Cannot write debug file")
        
        with patch('molbar.barcodes.run_calc.logger') as mock_logger:
            result = _run_molbar_calculation(file="molecule.xyz", debug=True)
            
            # Should still return the barcode
            assert result[0] == "test_barcode"
            # Should log warning about debug file failure
            mock_logger.warning.assert_called()
    

class TestIntegration:
    """Integration tests for run_calc module components."""

    def test_full_pipeline_coordinate_input(self):
        """Test full pipeline with coordinate input."""
        with patch('molbar.barcodes.run_calc.get_molbar') as mock_get_molbar:
            with patch('molbar.barcodes.run_calc._load_element_data') as mock_load_elements:
                
                mock_get_molbar.return_value = ("coord_barcode", None)
                mock_load_elements.return_value = ['H', 'C', 'N', 'O']
                
                coords = [[0, 0, 0], [1, 1, 1]]
                elements = ['H', 'C']
                
                result = _run_molbar_calculation(
                    coordinates=coords,
                    elements=elements,
                    total_charge=0,
                    mode="mb"
                )
                
                assert result == "coord_barcode"



if __name__ == "__main__":
    pytest.main([__file__])

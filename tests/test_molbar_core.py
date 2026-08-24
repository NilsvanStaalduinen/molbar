"""
Comprehensive tests for the molbar core module.

This module tests the core molecular barcode generation functionality,
including input validation, constraint handling, spectrum processing,
and barcode generation.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from molbar.barcodes.molbar import (
    get_molbar,
    _validate_molbar_inputs,
    _sort_element_counts,
    _get_molecular_formula,
    _get_rounded_spectrum_as_str,
    _get_molbar,
    _get_topobar,
    MolBarError,
    MoleculeInitializationError,
    ConstraintValidationError,
    BarcodeGenerationError,
    SpectrumProcessingError
)


class TestMolBarExceptions:
    """Test custom exception hierarchy."""
    
    def test_molbar_error_inheritance(self):
        """Test MolBarError is base exception."""
        error = MolBarError("test error")
        assert isinstance(error, Exception)
        assert str(error) == "test error"
    
    def test_molecule_initialization_error_inheritance(self):
        """Test MoleculeInitializationError inherits from MolBarError."""
        error = MoleculeInitializationError("init error")
        assert isinstance(error, MolBarError)
        assert isinstance(error, Exception)
    
    def test_constraint_validation_error_inheritance(self):
        """Test ConstraintValidationError inherits from MolBarError."""
        error = ConstraintValidationError("constraint error")
        assert isinstance(error, MolBarError)
        assert isinstance(error, Exception)
    
    def test_barcode_generation_error_inheritance(self):
        """Test BarcodeGenerationError inherits from MolBarError."""
        error = BarcodeGenerationError("barcode error")
        assert isinstance(error, MolBarError)
        assert isinstance(error, Exception)
    
    def test_spectrum_processing_error_inheritance(self):
        """Test SpectrumProcessingError inherits from MolBarError."""
        error = SpectrumProcessingError("spectrum error")
        assert isinstance(error, MolBarError)
        assert isinstance(error, Exception)


class TestInputValidation:
    """Test input validation functions."""
    
    def test_validate_molbar_inputs_file_only(self):
        """Test validation with file input only."""
        _validate_molbar_inputs("test.xyz", None, None, "mb", 0, 1, 0.75, 0.43)
        # Should not raise any exceptions
    
    def test_validate_molbar_inputs_coordinates_and_elements(self):
        """Test validation with coordinates and elements."""
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ["C", "H"]
        _validate_molbar_inputs(None, coords, elements, "mb", 0, 1, 0.75, 0.43)
        # Should not raise any exceptions
    
    def test_validate_molbar_inputs_no_input(self):
        """Test validation fails with no input."""
        with pytest.raises(ValueError, match="Either 'file' or both 'coordinates' and 'elements' must be provided"):
            _validate_molbar_inputs(None, None, None, "mb", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_coordinates_without_elements(self):
        """Test validation fails with coordinates but no elements."""
        coords = [[0.0, 0.0, 0.0]]
        with pytest.raises(ValueError, match="Either 'file' or both 'coordinates' and 'elements' must be provided"):
            _validate_molbar_inputs(None, coords, None, "mb", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_length_mismatch(self):
        """Test validation fails with coordinate/element length mismatch."""
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ["C"]
        with pytest.raises(ValueError, match="Coordinates and elements length mismatch"):
            _validate_molbar_inputs(None, coords, elements, "mb", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_invalid_coordinates(self):
        """Test validation fails with invalid coordinates."""
        coords = [[0.0, 0.0], [1.0, 0.0, 0.0]]  # 2D coordinate
        elements = ["C", "H"]
        with pytest.raises(ValueError, match="Invalid coordinate at index 0"):
            _validate_molbar_inputs(None, coords, elements, "mb", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_non_numeric_coordinates(self):
        """Test validation fails with non-numeric coordinates."""
        coords = [["a", "b", "c"], [1.0, 0.0, 0.0]]
        elements = ["C", "H"]
        with pytest.raises(ValueError, match="Invalid coordinate values at index 0"):
            _validate_molbar_inputs(None, coords, elements, "mb", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_invalid_mode(self):
        """Test validation fails with invalid mode."""
        with pytest.raises(ValueError, match="Invalid mode 'invalid'"):
            _validate_molbar_inputs("test.xyz", None, None, "invalid", 0, 1, 0.75, 0.43)
    
    def test_validate_molbar_inputs_invalid_charge(self):
        """Test validation fails with invalid charge."""
        with pytest.raises(ValueError, match="Invalid total_charge"):
            _validate_molbar_inputs("test.xyz", None, None, "mb", "invalid", 1, 0.75, 0.43)


class TestElementProcessing:
    """Test element counting and formula generation."""
    
    def test_sort_element_counts_hydrogen_at_end(self):
        """Test hydrogen is moved to end of element counts."""
        counts = [("H", 4), ("C", 2), ("O", 1)]
        result = _sort_element_counts(counts)
        expected = [("C", 2), ("O", 1), ("H", 4)]
        assert result == expected
    
    def test_sort_element_counts_no_hydrogen(self):
        """Test sorting without hydrogen."""
        counts = [("O", 1), ("C", 2), ("N", 1)]
        result = _sort_element_counts(counts)
        expected = [("C", 2), ("N", 1), ("O", 1)]
        assert result == expected
    
    def test_sort_element_counts_empty_list(self):
        """Test sorting empty list."""
        result = _sort_element_counts([])
        assert result == []
    
    def test_get_molecular_formula_simple(self):
        """Test molecular formula generation."""
        elements = ["C", "H", "H", "H", "H"]
        result = _get_molecular_formula(elements)
        assert result == "CH4"
    
    def test_get_molecular_formula_complex(self):
        """Test complex molecular formula."""
        elements = ["C", "C", "H", "H", "H", "H", "H", "H", "O"]
        result = _get_molecular_formula(elements)
        assert result == "C2OH6"
    
    def test_get_molecular_formula_empty_elements(self):
        """Test formula generation with empty elements."""
        with pytest.raises(ValueError, match="Elements list cannot be empty"):
            _get_molecular_formula([])
    
    def test_get_molecular_formula_invalid_elements(self):
        """Test formula generation with invalid elements."""
        with pytest.raises(ValueError, match="All elements must be non-empty strings"):
            _get_molecular_formula(["C", "", "H"])


class TestSpectrumProcessing:
    """Test spectrum processing functions."""
    
    def test_get_rounded_spectrum_as_str_basic(self):
        """Test basic spectrum string generation."""
        spectrum = [1.234, 2.567, 3.890]
        result = _get_rounded_spectrum_as_str(spectrum)
        assert result == "1 3 4"
    
    def test_get_rounded_spectrum_as_str_negative_zero(self):
        """Test spectrum string with negative zero handling."""
        spectrum = [-0.001, 0.001, 1.5]
        result = _get_rounded_spectrum_as_str(spectrum)
        assert result == "0 0 2"
    
    def test_get_rounded_spectrum_as_str_empty_spectrum(self):
        """Test empty spectrum."""
        result = _get_rounded_spectrum_as_str([])
        assert result == ""
    
    def test_get_rounded_spectrum_as_str_invalid_values(self):
        """Test spectrum with invalid values."""
        spectrum = [1.0, "invalid", 3.0]
        with pytest.raises(ValueError, match="Spectrum must contain only numeric values"):
            _get_rounded_spectrum_as_str(spectrum)
    
    def test_get_rounded_spectrum_as_str_numpy_values(self):
        """Test spectrum with numpy values."""
        spectrum = [np.float64(1.234), np.int32(2), np.float32(3.567)]
        result = _get_rounded_spectrum_as_str(spectrum)
        assert result == "1 2 4"


class TestBarcodeGeneration:
    """Test barcode generation functions."""
    
    @patch('molbar.barcodes.molbar.version')
    def test_get_molbar_basic(self, mock_version):
        """Test basic MolBar generation."""
        mock_version.return_value = "1.0.0"
        
        mol = Mock()
        mol.elements = ["C", "H", "H", "H", "H"]
        mol.total_charge = 0
        mol.multiplicity = 1
        mol.steric_thrs = 0.75
        mol.electronic_thrs = 0.66
        mol.topology_spectrum = [1.0, 2.0]
        mol.heavy_topology_spectrum = [3.0, 4.0]
        mol.topography_spectrum = [5.0, 6.0]
        mol.chirality_spectrum = [7.0, 8.0]
        mol.constraints = {}
        
        result = _get_molbar(mol)
        expected = "MolBar | 1.0.0 | CH4 | 0 | 1 | 1 2 | 3 4 | 5 6 | 7 8 "
        assert result == expected
    
    @patch('molbar.barcodes.molbar.version')
    def test_get_topobar_basic(self, mock_version):
        """Test basic TopoBar generation."""
        mock_version.return_value = "1.0.0"
        
        mol = Mock()
        mol.elements = ["C", "H", "H", "H", "H"]
        mol.total_charge = 0
        mol.multiplicity = 1
        mol.topology_spectrum = [1.0, 2.0]
        mol.heavy_topology_spectrum = [3.0, 4.0]
        mol.constraints = {}
        mol.electronic_thrs = 0.66
        mol.steric_thrs = 0.75
        result = _get_topobar(mol)
        expected = "TopoBar | 1.0.0 | CH4 | 0 | 1 | 1 2 | 3 4"
        assert result == expected
    
    @patch('molbar.barcodes.molbar.version')
    def test_get_molbar_with_charge(self, mock_version):
        """Test MolBar generation with charge."""
        mock_version.return_value = "1.0.0"
        
        mol = Mock()
        mol.elements = ["C", "H", "H", "H"]
        mol.total_charge = 1.0
        mol.multiplicity = 1
        mol.steric_thrs = 0.75
        mol.electronic_thrs = 0.66
        mol.topology_spectrum = [1.0]
        mol.heavy_topology_spectrum = [2.0]
        mol.topography_spectrum = [3.0]
        mol.chirality_spectrum = [4.0]
        mol.constraints = {}
        
        result = _get_molbar(mol)
        expected = "MolBar | 1.0.0 | CH3 | 1 | 1 | 1 | 2 | 3 | 4 "
        assert result == expected


class TestGetMolbarIntegration:
    """Test the main get_molbar function with mocked dependencies."""
    
    @patch('molbar.barcodes.molbar.Molecule')
    @patch('molbar.barcodes.molbar._define_bonds')
    @patch('molbar.barcodes.molbar._get_topology_barcode')
    @patch('molbar.barcodes.molbar._get_debug_path')
    @patch('molbar.barcodes.molbar._mkdir_debug_path')
    @patch('molbar.barcodes.molbar._prepare_debug_data')
    def test_get_molbar_topo_mode(self, mock_debug_data, mock_mkdir_debug, mock_debug_path, 
                                  mock_topo_barcode, mock_bonds, mock_molecule):
        """Test get_molbar in topology mode."""
        # Setup mocks
        mock_mol = Mock()
        mock_mol.topology_spectrum = [1.0, 2.0]
        mock_mol.heavy_topology_spectrum = [3.0, 4.0]
        mock_mol.elements = ["C", "H"]
        mock_mol.constraints = {}
        mock_mol.total_charge = 0
        mock_mol.multiplicity = 1
        mock_molecule.return_value = mock_mol
        mock_debug_path.return_value = "/debug/path"
        mock_debug_data.return_value = {"debug": "data"}
        
        
        with patch('molbar.barcodes.molbar.version', return_value="1.0.0"):
            result, debug = get_molbar(
                file="test.xyz",
                mode="topo",
                debug=True
            )
        
        # Verify TopoBar format
        assert "TopoBar" in result
        assert "CH" in result
        assert debug == {"debug": "data"}
        
        # Verify molecule initialization
        mock_molecule.assert_called_once_with("test.xyz", None, None, 0, 1, 0.75, 0.66)
        mock_bonds.assert_called_once_with(mock_mol)
        mock_topo_barcode.assert_called_once_with(mock_mol)
    
    @patch('molbar.barcodes.molbar.Molecule')
    @patch('molbar.barcodes.molbar._define_bonds')
    @patch('molbar.barcodes.molbar._get_topology_barcode')
    @patch('molbar.barcodes.molbar._calculate_priorities')
    @patch('molbar.barcodes.molbar._get_debug_path')
    @patch('molbar.barcodes.molbar._mkdir_debug_path')
    def test_get_molbar_full_mode(self, mock_mkdir_debug, mock_debug_path, mock_priorities,
                                  mock_topo_barcodef, mock_bonds, mock_molecule):
        """Test get_molbar in full mode with all pipeline steps."""
        # Setup mocks
        mock_mol = Mock()
        mock_mol.topology_spectrum = [1.0]
        mock_mol.heavy_topology_spectrum = [2.0]
        mock_mol.topography_spectrum = [3.0]
        mock_mol.chirality_spectrum = [4.0]
        mock_mol.elements = ["C"]
        mock_mol.total_charge = 0
        mock_mol.multiplicity = 1
        mock_mol.constraints = {}
        mock_mol.cn_matrix = Mock()
        mock_molecule.return_value = mock_mol
        mock_debug_path.return_value = "/debug/path"
        
        # Mock all pipeline functions
        with patch.multiple('molbar.barcodes.molbar',
                           _classify_geometries=Mock(),
                           _find_rings=Mock(),
                           #_analyze_rigid_bonds=Mock(),
                           _define_bond_constraints=Mock(),
                           _define_geometry_constraints=Mock(),
                           _define_ring_constraints=Mock(),
                           _define_double_bond_constraints=Mock(),
                           _define_allene_bond_constraints=Mock(),
                           _idealize_fragments=Mock(),
                           _analyze_hindered_single_bonds=Mock(),
                           _determine_absolute_configuration=Mock(),
                           _get_topography_barcode=Mock(),
                           _get_chirality_barcode=Mock(),
                           version=Mock(return_value="1.0.0")):
            
            result, debug = get_molbar(
                coordinates=[[0.0, 0.0, 0.0]],
                elements=["C"],
                debug=False
            )
        
        # Verify MolBar format
        assert "MolBar" in result
        assert "C" in result
        assert debug is None
        
        # Verify molecule initialization
        mock_molecule.assert_called_once_with(None, [[0.0, 0.0, 0.0]], ["C"], 0, 1, 0.75, 0.66)
    
    def test_get_molbar_invalid_inputs(self):
        """Test get_molbar with invalid inputs."""
        with pytest.raises(ValueError):
            get_molbar()  # No inputs provided
    
    @patch('molbar.barcodes.molbar.Molecule')
    def test_get_molbar_molecule_initialization_error(self, mock_molecule):
        """Test get_molbar with molecule initialization error."""
        mock_molecule.side_effect = Exception("Initialization failed")
        
        with pytest.raises(BarcodeGenerationError, match="Failed to generate molecular barcode"):
            get_molbar(file="test.xyz")


class TestErrorHandling:
    """Test error handling and logging."""
    
    
    @patch('molbar.barcodes.molbar.version')
    def test_barcode_generation_error_handling(self, mock_version):
        """Test barcode generation error handling."""
        mock_version.side_effect = Exception("Version error")
        
        mol = Mock()
        mol.elements = ["C"]
        
        with pytest.raises(BarcodeGenerationError, match="Failed to generate MolBar"):
            _get_molbar(mol)
    
    def test_spectrum_processing_error_handling(self):
        """Test spectrum processing error handling."""
        # Test with values that cause Decimal conversion errors
        spectrum = [float('inf'), 1.0, 2.0]
        
        with pytest.raises(SpectrumProcessingError, match="Failed to process spectrum"):
            _get_rounded_spectrum_as_str(spectrum)

"""
Tests for molbar.utils.moldiff module.

The moldiff module provides functionality to calculate differences between 
molecular barcodes to determine structural similarity and identify molecular changes.
"""
import pytest
from unittest.mock import patch
from molbar.utils.moldiff import (
    MolBarDifferenceError,
    parse_molbar,
    calculate_spectrum_difference,
    compare_molbars,
    compare_molecules_from_files,
    main
)


class TestMolBarDifferenceError:
    """Test the custom exception class."""
    
    def test_exception_creation(self):
        """Test that MolBarDifferenceError can be created and raised."""
        error_msg = "Test error message"
        with pytest.raises(MolBarDifferenceError) as exc_info:
            raise MolBarDifferenceError(error_msg)
        
        assert str(exc_info.value) == error_msg
    
    def test_exception_inheritance(self):
        """Test that MolBarDifferenceError inherits from Exception."""
        error = MolBarDifferenceError("test")
        assert isinstance(error, Exception)


class TestParseMolbar:
    """Test the parse_molbar function."""
    
    def test_valid_molbar_parsing(self):
        """Test parsing a valid MolBar string."""
        molbar_string = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 3.0 | 4.0 5.0 | 6.0 7.0 8.0 | 9.0"
        
        version, formula, charge, multiplicity, molbar_type, topo, heavy_topo, topography, chirality = parse_molbar(molbar_string)
        
        assert version == "1.0"
        assert formula == "C6H6"
        assert charge == "0"
        assert multiplicity == "1"
        assert molbar_type == "MolBar"
        assert topo == [1.0, 2.0, 3.0]
        assert heavy_topo == [4.0, 5.0]
        assert topography == [6.0, 7.0, 8.0]
        assert chirality == [9.0]
    
    def test_molbar_with_empty_spectra(self):
        """Test parsing MolBar with some empty spectra."""
        molbar_string = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | | 6.0 | "
        
        version, formula, charge, multiplicity, molbar_type, topo, heavy_topo, topography, chirality = parse_molbar(molbar_string)
        
        assert version == "1.0"
        assert formula == "C6H6"
        assert charge == "0"
        assert multiplicity == "1"
        assert topo == [1.0, 2.0]
        assert heavy_topo == []
        assert topography == [6.0]
        assert chirality == []
    
    def test_invalid_molbar_wrong_parts_count(self):
        """Test parsing MolBar with wrong number of parts."""
        molbar_string = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0"  # Only 5 parts instead of 8
        
        with pytest.raises(MolBarDifferenceError) as exc_info:
            parse_molbar(molbar_string)
        
        assert "Invalid MolBar format" in str(exc_info.value)
        assert "got 6 parts" in str(exc_info.value)
    
    def test_invalid_molbar_non_numeric_spectrum(self):
        """Test parsing MolBar with non-numeric values in spectrum."""
        molbar_string = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 abc 3.0 | 4.0 5.0 | 6.0 | 9.0"
        
        with pytest.raises(MolBarDifferenceError) as exc_info:
            parse_molbar(molbar_string)
        
        assert "Failed to parse MolBar string" in str(exc_info.value)


class TestCalculateSpectrumDifference:
    """Test the calculate_spectrum_difference function."""
    
    def test_equal_length_spectra(self):
        """Test calculation with equal length spectra."""
        spectrum1 = [1.0, 2.0, 3.0]
        spectrum2 = [0.5, 1.5, 2.5]
        
        result = calculate_spectrum_difference(spectrum1, spectrum2)
        
        assert result == [0.5, 0.5, 0.5]
    
    def test_identical_spectra(self):
        """Test calculation with identical spectra."""
        spectrum1 = [1.0, 2.0, 3.0]
        spectrum2 = [1.0, 2.0, 3.0]
        
        result = calculate_spectrum_difference(spectrum1, spectrum2)
        
        assert result == [0.0, 0.0, 0.0]
    
    def test_empty_spectra(self):
        """Test calculation with empty spectra."""
        spectrum1 = []
        spectrum2 = []
        
        result = calculate_spectrum_difference(spectrum1, spectrum2)
        
        assert result == []

class TestCompareMolbars:
    """Test the compare_molbars function."""
    
    def test_identical_molbars(self):
        """Test comparison of identical MolBars."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2, None, None)
        
        assert result == "Identical"
    
    def test_longer_chirality_spectrum_is_not_reported_identical(self):
        """
        Spectra are differenced over their common prefix, so an extra trailing
        chirality entry must still be caught rather than read as identical.
        """
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0 9.0"

        result, _ = compare_molbars(molbar1, molbar2, None, None)

        assert result == "Different number of fragments"

    def test_longer_topology_spectrum_is_not_reported_identical(self):
        """Same guard for a trailing topology entry."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 9.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"

        result, _ = compare_molbars(molbar1, molbar2, None, None)

        assert result == "Different number of atoms"

    def test_different_formulas(self):
        """Test comparison of MolBars with different molecular formulas."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H12 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2, None, None)
        
        assert result == "Different Molecules"
        assert spectrum_diff == "Formula, charge or multiplicity mismatch"
    
    def test_different_topology(self):
        """Test comparison with different topology spectra."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 2.0 3.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2, None, None)
        
        assert result == "Different Connectivity"
        assert "Topology:" in spectrum_diff
    
    def test_different_topography(self):
        """Test comparison with different topography spectra."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 6.0 7.0 | 7.0 8.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2, None, None)
        
        assert result.startswith("Different Topography")
        assert "Topography:" in spectrum_diff
    
    def test_different_chirality(self):
        """Test comparison with different chirality spectra."""
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 8.0 9.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2, None, None)
        
        assert result == "Different Chirality"
        assert "Chirality:" in spectrum_diff


class TestCompareMoleculesFromFiles:
    """Test the compare_molecules_from_files function."""
    
    @patch('molbar.utils.moldiff.get_molbar_from_coordinates_moldiff')
    @patch('molbar.utils.moldiff.read')
    def test_successful_file_comparison(self, mock_read, mock_get_molbar):
        """Test successful comparison of molecules from files."""
        # Mock ASE Atoms objects
        mock_atoms1 = type('Atoms', (), {
            'get_positions': lambda self: [[0, 0, 0], [1, 0, 0]],
            'get_atomic_numbers': lambda self: [6, 6]
        })()
        mock_atoms2 = type('Atoms', (), {
            'get_positions': lambda self: [[0, 0, 0], [1.1, 0, 0]],
            'get_atomic_numbers': lambda self: [6, 6]
        })()
        mock_read.side_effect = [mock_atoms1, mock_atoms2]
        
        molbar1 = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        molbar2 = "MolBar | 1.0 | C6H6 | 0 | 1 | 2.0 3.0 | 3.0 4.0 | 5.0 6.0 | 7.0 8.0"
        mock_get_molbar.side_effect = [(molbar1, {}), (molbar2, {})]
        
        result, spectrum_diff = compare_molecules_from_files("file1.xyz", "file2.xyz")
        
        assert result == "Different Connectivity"
        assert "Topology:" in spectrum_diff
        
        # Verify the functions were called correctly
        assert mock_read.call_count == 2
        assert mock_get_molbar.call_count == 2
    
    @patch('molbar.utils.moldiff.get_molbar_from_coordinates_moldiff')
    @patch('molbar.utils.moldiff.read')
    def test_file_processing_failure(self, mock_read, mock_get_molbar):
        """Test handling when file processing fails."""
        # Mock ASE Atoms object for first file
        mock_atoms1 = type('Atoms', (), {
            'get_positions': lambda self: [[0, 0, 0]],
            'get_atomic_numbers': lambda self: [6]
        })()
        mock_read.return_value = mock_atoms1
        
        # First call returns None (barcode generation fails)
        mock_get_molbar.return_value = (None, {})
        
        with pytest.raises(MolBarDifferenceError) as exc_info:
            compare_molecules_from_files("file1.xyz", "file2.xyz")
        
        assert "Failed to generate barcode for file1.xyz" in str(exc_info.value)


class TestMainFunction:
    """Test the main command-line interface function."""
    
    @patch('molbar.utils.moldiff.compare_molecules_from_files')
    @patch('sys.argv', ['moldiff', 'mol1.xyz', 'mol2.xyz'])
    @patch('pathlib.Path.exists')
    def test_two_file_comparison(self, mock_exists, mock_compare):
        """Test main function with two files."""
        mock_exists.return_value = True
        mock_compare.return_value = ("Different Connectivity", "Topology: [1 0]")
        
        with patch('builtins.print') as mock_print:
            try:
                main()
            except SystemExit:
                pass
        
        mock_compare.assert_called_once_with('mol1.xyz', 'mol2.xyz')
        mock_print.assert_any_call("Different Connectivity")
        mock_print.assert_any_call("MolBarDiff: Topology: [1 0]")
    
    @patch('sys.argv', ['moldiff', 'nonexistent.xyz', 'mol2.xyz'])
    @patch('pathlib.Path.exists')
    def test_nonexistent_file_error(self, mock_exists):
        """Test main function with nonexistent file."""
        mock_exists.side_effect = [False, True]
        
        with patch('builtins.print') as mock_print:
            with pytest.raises(SystemExit) as exc_info:
                main()
        
        assert exc_info.value.code == 1
        mock_print.assert_any_call("❌ Error: File not found: nonexistent.xyz")


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""
    
    def test_realistic_molbar_comparison_scenario(self):
        """Test a realistic scenario with valid MolBar data."""
        molbar_benzene = "MolBar | 2.0 | C6H6 | 0 | 1 | 6.0 6.0 4.0 4.0 2.0 0.0 | 6.0 6.0 4.0 0.0 | 1.5 1.5 1.0 0.5 | "
        molbar_cyclohex = "MolBar | 2.0 | C6H12 | 0 | 1 | 6.0 6.0 4.0 4.0 2.0 0.0 | 6.0 6.0 4.0 0.0 | 2.0 2.0 1.5 1.0 | "
        
        result, spectrum_diff = compare_molbars(molbar_benzene, molbar_cyclohex, None, None)
        
        assert result == "Different Molecules"
        assert spectrum_diff == "Formula, charge or multiplicity mismatch"
    
    def test_stereoisomer_comparison_scenario(self):
        """Test comparison of stereoisomers (different chirality only)."""
        molbar_r = "MolBar | 2.0 | C5H10O | 0 | 1 | 5.0 4.0 3.0 2.0 1.0 | 5.0 4.0 3.0 | 2.0 1.5 1.0 | 1.0 0.5"
        molbar_s = "MolBar | 2.0 | C5H10O | 0 | 1 | 5.0 4.0 3.0 2.0 1.0 | 5.0 4.0 3.0 | 2.0 1.5 1.0 | -1.0 -0.5"
        
        result, spectrum_diff = compare_molbars(molbar_r, molbar_s, None, None)
        
        assert result == "Different Chirality"
        assert "Chirality:" in spectrum_diff
    


class TestEdgeCasesAndErrorHandling:
    """Test edge cases and error handling scenarios."""
    
    def test_special_characters_in_formula(self):
        """Test handling of special characters in molecular formula."""
        molbar1 = "MolBar | 2.0 | [Pt(NH3)4]Cl2 | +2 | 1 | 1.0 2.0 | 3.0 | 4.0 | "
        molbar2 = "MolBar | 2.0 | [Pt(NH3)4]Cl2 | +2 | 1 | 1.0 2.0 | 3.0 | 4.0 | "
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2)
        
        assert result == "Identical"
    
    def test_negative_eigenvalues_in_spectra(self):
        """Test handling of negative eigenvalues in spectra."""
        molbar1 = "MolBar | 2.0 | C6H6 | 0 | 1 | -1.0 0.0 1.0 | -0.5 0.5 | -2.0 | -1.0"
        molbar2 = "MolBar | 2.0 | C6H6 | 0 | 1 | -2.0 -1.0 0.0 | -1.5 -0.5 | -3.0 | -2.0"
        
        result, spectrum_diff = compare_molbars(molbar1, molbar2)
        
        assert result == "Different Connectivity"
        assert "Topology:" in spectrum_diff
    
    def test_unicode_characters_in_molbar(self):
        """Test handling of unicode characters in MolBar."""
        molbar_unicode = "MolBar | 2.0 | C₆H₆ | 0 | 1 | 1.0 2.0 | 3.0 | 4.0 | "
        molbar_normal = "MolBar | 2.0 | C6H6 | 0 | 1 | 1.0 2.0 | 3.0 | 4.0 | "
        
        result, spectrum_diff = compare_molbars(molbar_unicode, molbar_normal)
        
        assert result == "Different Molecules"
        assert spectrum_diff == "Formula, charge or multiplicity mismatch"


if __name__ == "__main__":
    molbar_string = "MolBar | 1.0 | C6H6 | 0 | 1 | 1.0 2.0 3.0 | 4.0 5.0 | 6.0 7.0 8.0 | 9.0"
        
    version, formula, charge, multiplicity, molbar_type, topo, heavy_topo, topography, chirality = parse_molbar(molbar_string)
    print(f"Version: {version}")
    print(f"Formula: {formula}")
    print(f"Charge: {charge}")
    print(f"Multiplicity: {multiplicity}")
    print(f"MolBar Type: {molbar_type}")
    print(f"Topology Spectrum: {topo}")
    print(f"Heavy Topology Spectrum: {heavy_topo}")
    print(f"Topography Spectrum: {topography}")
    print(f"Chirality Spectrum: {chirality}")
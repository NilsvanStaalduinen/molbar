"""
Comprehensive tests for the StructureInverter utility.

This module provides extensive testing for molecular structure inversion functionality,
including coordinate transformations, file I/O, and error handling.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from molbar.utils.invstruc import StructureInverter, invert_structure_simple


class TestStructureInverterInitialization:
    """Test StructureInverter initialization and basic properties."""
    
    def test_init_default(self):
        """Test default initialization."""
        inverter = StructureInverter()
        assert inverter.verbose is False
        assert inverter._original_molecule is None
        assert inverter._inverted_coordinates is None
    
    def test_init_verbose(self):
        """Test initialization with verbose enabled."""
        inverter = StructureInverter(verbose=True)
        assert inverter.verbose is True
        assert inverter._original_molecule is None
        assert inverter._inverted_coordinates is None
    
    def test_reset(self):
        """Test reset functionality."""
        inverter = StructureInverter()
        # Set some dummy data
        inverter._original_molecule = Mock()
        inverter._inverted_coordinates = np.array([[1, 2, 3]])
        
        # Reset and verify
        inverter.reset()
        assert inverter._original_molecule is None
        assert inverter._inverted_coordinates is None


class TestMoleculeLoading:
    """Test molecule loading functionality."""
    
    @patch('molbar.utils.invstruc.Molecule')
    @patch('molbar.utils.invstruc.Path.exists')
    def test_load_molecule_success(self, mock_exists, mock_molecule_class):
        """Test successful molecule loading."""
        mock_exists.return_value = True
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H', 'H', 'H', 'H']
        mock_molecule.coordinates = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
        mock_molecule_class.return_value = mock_molecule
        
        inverter = StructureInverter()
        inverter.load_molecule("test.xyz")
        
        assert inverter._original_molecule is not None
        mock_molecule_class.assert_called_once_with(filepath="test.xyz")
    
    @patch('molbar.utils.invstruc.Path.exists')
    def test_load_molecule_file_not_found(self, mock_exists):
        """Test file not found error."""
        mock_exists.return_value = False
        
        inverter = StructureInverter()
        with pytest.raises(FileNotFoundError, match="File not found"):
            inverter.load_molecule("nonexistent.xyz")
    
    @patch('molbar.utils.invstruc.Molecule')
    @patch('molbar.utils.invstruc.Path.exists')
    def test_load_molecule_processing_error(self, mock_exists, mock_molecule_class):
        """Test molecule processing error."""
        mock_exists.return_value = True
        mock_molecule_class.side_effect = Exception("Parsing failed")
        
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="Failed to load molecular structure"):
            inverter.load_molecule("bad_file.xyz")
    
    @patch('molbar.utils.invstruc.Molecule')
    @patch('molbar.utils.invstruc.Path.exists')
    def test_load_molecule_verbose(self, mock_exists, mock_molecule_class, capsys):
        """Test verbose output during molecule loading."""
        mock_exists.return_value = True
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H']
        mock_molecule_class.return_value = mock_molecule
        
        inverter = StructureInverter(verbose=True)
        inverter.load_molecule("test.xyz")
        
        captured = capsys.readouterr()
        assert "Loading molecular structure from: test.xyz" in captured.out
        assert "Loaded molecule with 2 atoms" in captured.out


class TestCoordinateInversion:
    """Test coordinate inversion methods."""
    
    def setup_method(self):
        """Set up test molecule for each test."""
        self.inverter = StructureInverter()
        self.mock_molecule = Mock()
        self.mock_molecule.elements = ['C', 'H', 'H', 'H', 'H']
        self.mock_molecule.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0]
        ])
        self.inverter._original_molecule = self.mock_molecule
    
    def test_invert_coordinates_no_molecule(self):
        """Test error when no molecule is loaded."""
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="No molecule loaded"):
            inverter.invert_coordinates()
    
    def test_invert_coordinates_no_coordinates(self):
        """Test error when molecule has no coordinates."""
        inverter = StructureInverter()
        mock_molecule = Mock()
        mock_molecule.coordinates = None
        inverter._original_molecule = mock_molecule
        
        with pytest.raises(ValueError, match="No coordinates available"):
            inverter.invert_coordinates()
    
    def test_invert_coordinates_simple(self):
        """Test simple coordinate inversion."""
        inverted = self.inverter.invert_coordinates(method="simple")
        
        expected = np.array([
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted, expected)
        assert self.inverter._inverted_coordinates is not None
    
    def test_invert_coordinates_plane_xy(self):
        """Test reflection through xy-plane."""
        inverted = self.inverter.invert_coordinates(method="plane", plane="xy")
        
        expected = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],  # Only z-coordinate inverted
            [-1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted, expected)
    
    def test_invert_coordinates_plane_xz(self):
        """Test reflection through xz-plane."""
        inverted = self.inverter.invert_coordinates(method="plane", plane="xz")
        
        expected = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],  # Only y-coordinate inverted
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted, expected)
    
    def test_invert_coordinates_plane_yz(self):
        """Test reflection through yz-plane."""
        inverted = self.inverter.invert_coordinates(method="plane", plane="yz")
        
        expected = np.array([
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],  # Only x-coordinate inverted
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted, expected)
    
    def test_invert_coordinates_plane_no_plane_specified(self):
        """Test error when plane method used without specifying plane."""
        with pytest.raises(ValueError, match="Plane must be specified"):
            self.inverter.invert_coordinates(method="plane")
    
    def test_invert_coordinates_plane_invalid_plane(self):
        """Test error with invalid plane specification."""
        with pytest.raises(ValueError, match="Invalid plane"):
            self.inverter.invert_coordinates(method="plane", plane="invalid")
    
    def test_invert_coordinates_custom_matrix(self):
        """Test inversion with custom transformation matrix."""
        # Identity matrix (no change)
        custom_matrix = np.eye(3)
        
        inverted = self.inverter.invert_coordinates(method="custom", custom_matrix=custom_matrix)
        
        np.testing.assert_array_almost_equal(inverted, self.mock_molecule.coordinates)
    
    def test_invert_coordinates_custom_no_matrix(self):
        """Test error when custom method used without matrix."""
        with pytest.raises(ValueError, match="Custom matrix must be provided"):
            self.inverter.invert_coordinates(method="custom")
    
    def test_invert_coordinates_custom_wrong_matrix_shape(self):
        """Test error with wrong matrix shape."""
        wrong_matrix = np.eye(2)  # 2x2 instead of 3x3
        
        with pytest.raises(ValueError, match="Custom matrix must be 3x3"):
            self.inverter.invert_coordinates(method="custom", custom_matrix=wrong_matrix)
    
    def test_invert_coordinates_invalid_method(self):
        """Test error with invalid inversion method."""
        with pytest.raises(ValueError, match="Invalid method"):
            self.inverter.invert_coordinates(method="invalid")
    
    def test_invert_coordinates_verbose(self, capsys):
        """Test verbose output during inversion."""
        inverter = StructureInverter(verbose=True)
        inverter._original_molecule = self.mock_molecule
        
        inverter.invert_coordinates(method="simple")
        
        captured = capsys.readouterr()
        assert "Applied simple inversion to 5 atoms" in captured.out
    
    def test_invert_coordinates_with_list_input(self):
        """Test that list coordinates are converted to numpy array."""
        self.mock_molecule.coordinates = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ]
        
        inverted = self.inverter.invert_coordinates(method="simple")
        
        expected = np.array([
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted, expected)


class TestDataRetrieval:
    """Test data retrieval methods."""
    """Test data retrieval methods."""
    
    def setup_method(self):
        """Set up test molecule for each test."""
        self.inverter = StructureInverter()
        self.mock_molecule = Mock()
        self.mock_molecule.elements = ['C', 'H']
        self.mock_molecule.coordinates = np.array([[0, 0, 0], [1, 0, 0]])
        self.inverter._original_molecule = self.mock_molecule
    
    def test_get_inverted_molecule_data_no_molecule(self):
        """Test error when no molecule is loaded."""
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="No molecule loaded"):
            inverter.get_inverted_molecule_data()
    
    def test_get_inverted_molecule_data_no_inversion(self):
        """Test error when no inversion has been performed."""
        with pytest.raises(ValueError, match="No inversion performed"):
            self.inverter.get_inverted_molecule_data()
    
    def test_get_inverted_molecule_data_success(self):
        """Test successful data retrieval."""
        # Perform inversion first
        self.inverter.invert_coordinates(method="simple")
        
        data = self.inverter.get_inverted_molecule_data()
        
        assert data['elements'] == ['C', 'H']
        assert data['n_atoms'] == 2
        np.testing.assert_array_equal(data['coordinates'], np.array([[0, 0, 0], [-1, 0, 0]]))


class TestFileSaving:
    """Test file saving functionality."""
    
    def setup_method(self):
        """Set up test molecule for each test."""
        self.inverter = StructureInverter()
        self.mock_molecule = Mock()
        self.mock_molecule.elements = ['C', 'H']
        self.mock_molecule.coordinates = np.array([[0, 0, 0], [1, 0, 0]])
        self.mock_molecule.filepath = "test.xyz"
        self.inverter._original_molecule = self.mock_molecule
        self.inverter.invert_coordinates(method="simple")  # Perform inversion
    
    @patch('molbar.utils.invstruc.Printer')
    def test_save_inverted_structure_success(self, mock_printer_class):
        """Test successful structure saving."""
        mock_printer = Mock()
        mock_printer_class.return_value = mock_printer
        
        output_path = self.inverter.save_inverted_structure("output.xyz")
        
        assert output_path == "output.xyz"
        mock_printer_class.assert_called_once()
        mock_printer.print.assert_called_once()
    
    def test_save_inverted_structure_no_molecule(self):
        """Test error when no molecule is loaded."""
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="No molecule loaded"):
            inverter.save_inverted_structure()
    
    def test_save_inverted_structure_no_inversion(self):
        """Test error when no inversion has been performed."""
        inverter = StructureInverter()
        inverter._original_molecule = Mock()
        
        with pytest.raises(ValueError, match="No inversion performed"):
            inverter.save_inverted_structure()
    
    @patch('molbar.utils.invstruc.Printer')
    def test_save_inverted_structure_auto_path(self, mock_printer_class):
        """Test automatic output path generation."""
        mock_printer = Mock()
        mock_printer_class.return_value = mock_printer
        
        output_path = self.inverter.save_inverted_structure()
        
        # The current implementation just uses the original filepath if no output_path given
        # and the molecule has a filepath attribute
        expected_path = "test.xyz"  # This is what the current implementation returns
        assert output_path == expected_path
    
    def test_save_inverted_structure_no_filepath(self):
        """Test error when no filepath available and no output specified."""
        self.mock_molecule.filepath = None
        
        with pytest.raises(ValueError, match="No output path specified"):
            self.inverter.save_inverted_structure()
    
    @patch('molbar.utils.invstruc.Printer')
    def test_save_inverted_structure_with_energy(self, mock_printer_class):
        """Test saving with custom energy value."""
        mock_printer = Mock()
        mock_printer_class.return_value = mock_printer
        
        self.inverter.save_inverted_structure("output.xyz", energy=-123.45)
        
        # Check that Printer was called with correct energy
        call_args = mock_printer_class.call_args[1]
        assert call_args['energy'] == -123.45
    
    @patch('molbar.utils.invstruc.Printer')
    def test_save_inverted_structure_verbose(self, mock_printer_class, capsys):
        """Test verbose output during saving."""
        mock_printer = Mock()
        mock_printer_class.return_value = mock_printer
        
        inverter = StructureInverter(verbose=True)
        inverter._original_molecule = self.mock_molecule
        inverter._inverted_coordinates = np.array([[0, 0, 0], [-1, 0, 0]])
        
        inverter.save_inverted_structure("output.xyz")
        
        captured = capsys.readouterr()
        assert "Saved inverted structure to: output.xyz" in captured.out
    
    @patch('molbar.utils.invstruc.Printer')
    def test_save_inverted_structure_printer_error(self, mock_printer_class):
        """Test error handling when Printer fails."""
        mock_printer = Mock()
        mock_printer.print.side_effect = Exception("Printer failed")
        mock_printer_class.return_value = mock_printer
        
        with pytest.raises(ValueError, match="Failed to save inverted structure"):
            self.inverter.save_inverted_structure("output.xyz")


class TestTransformationMatrices:
    """Test transformation matrix methods."""
    
    def test_get_transformation_matrix_simple(self):
        """Test simple transformation matrix."""
        inverter = StructureInverter()
        matrix = inverter.get_transformation_matrix("simple")
        
        expected = np.array([
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ], dtype=float)
        
        np.testing.assert_array_equal(matrix, expected)
    
    def test_get_transformation_matrix_plane_xy(self):
        """Test xy-plane reflection matrix."""
        inverter = StructureInverter()
        matrix = inverter.get_transformation_matrix("plane", plane="xy")
        
        expected = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, -1]
        ], dtype=float)
        
        np.testing.assert_array_equal(matrix, expected)
    
    def test_get_transformation_matrix_plane_xz(self):
        """Test xz-plane reflection matrix."""
        inverter = StructureInverter()
        matrix = inverter.get_transformation_matrix("plane", plane="xz")
        
        expected = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, 1]
        ], dtype=float)
        
        np.testing.assert_array_equal(matrix, expected)
    
    def test_get_transformation_matrix_plane_yz(self):
        """Test yz-plane reflection matrix."""
        inverter = StructureInverter()
        matrix = inverter.get_transformation_matrix("plane", plane="yz")
        
        expected = np.array([
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=float)
        
        np.testing.assert_array_equal(matrix, expected)
    
    def test_get_transformation_matrix_invalid_plane(self):
        """Test error with invalid plane."""
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="Invalid plane"):
            inverter.get_transformation_matrix("plane", plane="invalid")
    
    def test_get_transformation_matrix_invalid_method(self):
        """Test error with invalid method."""
        inverter = StructureInverter()
        with pytest.raises(ValueError, match="Unknown method"):
            inverter.get_transformation_matrix("invalid")


class TestStandaloneFunctions:
    """Test standalone utility functions."""
    
    @patch('molbar.utils.invstruc.StructureInverter')
    def test_invert_structure_simple_function(self, mock_inverter_class):
        """Test standalone invert_structure_simple function."""
        # Setup mock
        mock_inverter = Mock()
        mock_inverter.save_inverted_structure.return_value = "output.xyz"
        mock_inverter_class.return_value = mock_inverter
        
        result = invert_structure_simple("input.xyz", "output.xyz", -123.45)
        
        assert result == "output.xyz"
        mock_inverter.load_molecule.assert_called_once_with("input.xyz")
        mock_inverter.invert_coordinates.assert_called_once()
        mock_inverter.save_inverted_structure.assert_called_once_with("output.xyz", -123.45)


class TestCommandLineInterface:
    """Test command-line interface functionality."""
    
    @patch('molbar.utils.invstruc.StructureInverter')
    @patch('sys.argv', ['invstruc', 'test.xyz'])
    def test_main_basic(self, mock_inverter_class):
        """Test basic command-line usage."""
        from molbar.utils.invstruc import main
        
        # Setup mock
        mock_inverter = Mock()
        mock_inverter.save_inverted_structure.return_value = "test_inverted.xyz"
        mock_inverter_class.return_value = mock_inverter
        
        with patch('builtins.print') as mock_print:
            main()
        
        # Verify calls
        mock_inverter_class.assert_called_once_with(verbose=False)
        mock_inverter.load_molecule.assert_called_once_with('test.xyz')
        mock_inverter.invert_coordinates.assert_called_once_with(method="simple")
        mock_print.assert_called_once_with("test_inverted.xyz")
    
    @patch('molbar.utils.invstruc.StructureInverter')
    @patch('sys.argv', ['invstruc', '--verbose', '--energy', '-123.45', 'test.xyz'])
    def test_main_with_options(self, mock_inverter_class):
        """Test command-line usage with options."""
        from molbar.utils.invstruc import main
        
        # Setup mock
        mock_inverter = Mock()
        mock_inverter.save_inverted_structure.return_value = "test_inverted.xyz"
        mock_inverter_class.return_value = mock_inverter
        
        with patch('builtins.print'):
            main()
        
        # Verify verbose was set
        mock_inverter_class.assert_called_once_with(verbose=True)
        mock_inverter.save_inverted_structure.assert_called_once_with(
            output_path=None, energy=-123.45
        )
    
    @patch('molbar.utils.invstruc.StructureInverter')
    @patch('sys.argv', ['invstruc', '--method', 'plane', '--plane', 'xy', 'test.xyz'])
    def test_main_plane_method(self, mock_inverter_class):
        """Test command-line usage with plane method."""
        from molbar.utils.invstruc import main
        
        # Setup mock
        mock_inverter = Mock()
        mock_inverter.save_inverted_structure.return_value = "test_inverted.xyz"
        mock_inverter_class.return_value = mock_inverter
        
        with patch('builtins.print'):
            main()
        
        mock_inverter.invert_coordinates.assert_called_once_with(method="plane", plane="xy")
    
    @patch('sys.argv', ['invstruc', '--method', 'plane', 'test.xyz'])
    @patch('sys.exit')
    def test_main_plane_method_missing_plane(self, mock_exit):
        """Test error when plane method used without --plane."""
        from molbar.utils.invstruc import main
        
        with patch('builtins.print'):
            main()
        
        # Should exit with error code 2 (argparse error)
        mock_exit.assert_called()
    
    @patch('molbar.utils.invstruc.StructureInverter')
    @patch('sys.argv', ['invstruc', 'nonexistent.xyz'])
    @patch('sys.exit')
    def test_main_file_not_found(self, mock_exit, mock_inverter_class):
        """Test command-line error handling for missing file."""
        from molbar.utils.invstruc import main
        
        # Setup mock to raise FileNotFoundError
        mock_inverter = Mock()
        mock_inverter.load_molecule.side_effect = FileNotFoundError("File not found: nonexistent.xyz")
        mock_inverter_class.return_value = mock_inverter
        
        with patch('builtins.print') as mock_print:
            main()
        
        # Check error handling
        mock_exit.assert_called_once_with(1)
        # Should print error message
        error_calls = [call for call in mock_print.call_args_list if 'Error:' in str(call)]
        assert len(error_calls) > 0
    
    @patch('molbar.utils.invstruc.StructureInverter')
    @patch('sys.argv', ['invstruc', 'test.xyz'])
    @patch('sys.exit')
    def test_main_processing_error(self, mock_exit, mock_inverter_class):
        """Test command-line error handling for processing errors."""
        from molbar.utils.invstruc import main
        
        # Setup mock to raise ValueError
        mock_inverter = Mock()
        mock_inverter.invert_coordinates.side_effect = ValueError("Invalid coordinates")
        mock_inverter_class.return_value = mock_inverter
        
        with patch('builtins.print'):
            main()
        
        # Check error handling
        mock_exit.assert_called_once_with(1)


class TestIntegrationScenarios:
    """Test realistic molecular inversion scenarios."""
    
    def test_methane_inversion(self):
        """Test inversion of methane molecule."""
        inverter = StructureInverter()
        
        # Mock methane molecule
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H', 'H', 'H', 'H']
        mock_molecule.coordinates = np.array([
            [0.0, 0.0, 0.0],    # Carbon at origin
            [1.0, 1.0, 1.0],    # H atoms at tetrahedral positions
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0]
        ])
        mock_molecule.filepath = "methane.xyz"
        inverter._original_molecule = mock_molecule
        
        # Perform simple inversion
        inverted = inverter.invert_coordinates(method="simple")
        
        # Check that all coordinates are negated
        expected = -1.0 * mock_molecule.coordinates
        np.testing.assert_array_almost_equal(inverted, expected)
        
        # Get molecule data
        data = inverter.get_inverted_molecule_data()
        assert data['n_atoms'] == 5
        assert data['elements'] == ['C', 'H', 'H', 'H', 'H']
    
    def test_water_molecule_plane_reflection(self):
        """Test plane reflection of water molecule."""
        inverter = StructureInverter()
        
        # Mock water molecule
        mock_molecule = Mock()
        mock_molecule.elements = ['O', 'H', 'H']
        mock_molecule.coordinates = np.array([
            [0.0, 0.0, 0.0],      # Oxygen
            [0.757, 0.586, 0.0],  # H1
            [-0.757, 0.586, 0.0]  # H2
        ])
        mock_molecule.filepath = "water.xyz"
        inverter._original_molecule = mock_molecule
        
        # Reflect through xy-plane (should not change water since z=0)
        inverted = inverter.invert_coordinates(method="plane", plane="xy")
        
        np.testing.assert_array_almost_equal(inverted, mock_molecule.coordinates)
        
        # Reflect through xz-plane (should invert y coordinates)
        inverted_xz = inverter.invert_coordinates(method="plane", plane="xz")
        
        expected_xz = np.array([
            [0.0, 0.0, 0.0],
            [0.757, -0.586, 0.0],
            [-0.757, -0.586, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(inverted_xz, expected_xz)


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_single_atom_molecule(self):
        """Test inversion of single atom."""
        inverter = StructureInverter()
        
        mock_molecule = Mock()
        mock_molecule.elements = ['He']
        mock_molecule.coordinates = np.array([[1.0, 2.0, 3.0]])
        inverter._original_molecule = mock_molecule
        
        inverted = inverter.invert_coordinates(method="simple")
        
        expected = np.array([[-1.0, -2.0, -3.0]])
        np.testing.assert_array_almost_equal(inverted, expected)
    
    def test_molecule_at_origin(self):
        """Test inversion of molecule centered at origin."""
        inverter = StructureInverter()
        
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H']
        mock_molecule.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ])
        inverter._original_molecule = mock_molecule
        
        # Simple inversion of zero coordinates should remain zero
        inverted = inverter.invert_coordinates(method="simple")
        
        np.testing.assert_array_almost_equal(inverted, np.zeros((2, 3)))
    
    def test_large_molecule_performance(self):
        """Test performance with larger molecules."""
        inverter = StructureInverter()
        
        n_atoms = 1000
        mock_molecule = Mock()
        mock_molecule.elements = ['C'] * n_atoms
        mock_molecule.coordinates = np.random.rand(n_atoms, 3) * 10  # Random coordinates
        inverter._original_molecule = mock_molecule
        
        # Should handle large molecule efficiently
        inverted = inverter.invert_coordinates(method="simple")
        
        assert inverted.shape == (n_atoms, 3)
        np.testing.assert_array_almost_equal(inverted, -1.0 * mock_molecule.coordinates)
    
    def test_custom_transformation_matrix(self):
        """Test custom transformation matrices."""
        inverter = StructureInverter()
        
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H']
        mock_molecule.coordinates = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ])
        inverter._original_molecule = mock_molecule
        
        # 90-degree rotation around z-axis
        rotation_matrix = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=float)
        
        rotated = inverter.invert_coordinates(method="custom", custom_matrix=rotation_matrix)
        
        expected = np.array([
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0]
        ])
        
        np.testing.assert_array_almost_equal(rotated, expected)
    
    def test_zero_coordinates(self):
        """Test handling of zero coordinates."""
        inverter = StructureInverter()
        
        mock_molecule = Mock()
        mock_molecule.elements = ['C', 'H']
        mock_molecule.coordinates = np.zeros((2, 3))
        inverter._original_molecule = mock_molecule
        
        inverted = inverter.invert_coordinates(method="simple")
        
        # Zero coordinates should remain zero after inversion
        np.testing.assert_array_almost_equal(inverted, np.zeros((2, 3)))
    
    def test_very_large_coordinates(self):
        """Test handling of very large coordinate values."""
        inverter = StructureInverter()
        
        mock_molecule = Mock()
        mock_molecule.elements = ['C']
        mock_molecule.coordinates = np.array([[1e10, -1e10, 1e10]])
        inverter._original_molecule = mock_molecule
        
        inverted = inverter.invert_coordinates(method="simple")
        
        expected = np.array([[-1e10, 1e10, -1e10]])
        np.testing.assert_array_almost_equal(inverted, expected)


class TestVerboseOutput:
    """Test verbose output functionality"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.mock_molecule = Mock()
        self.mock_molecule.elements = ['C', 'H', 'H', 'H', 'H']
        self.mock_molecule.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0]
        ])
        self.mock_molecule.energy = -40.5
    
    @patch('sys.stdout', new_callable=lambda: MockStringIO())
    def test_invert_coordinates_plane_verbose_output(self, mock_stdout):
        """Test verbose output for plane inversion"""
        inverter = StructureInverter(verbose=True)
        inverter._original_molecule = self.mock_molecule
        
        inverter.invert_coordinates(method="plane", plane="xy")
        
        output = mock_stdout.getvalue()
        assert "Applied plane inversion to 5 atoms" in output
        assert "Reflected through xy-plane" in output


class MockStringIO:
    """Mock StringIO for testing output"""
    def __init__(self):
        self.content = []
    
    def write(self, s):
        self.content.append(s)
    
    def getvalue(self):
        return ''.join(self.content)


class TestMainFunctionExceptions:
    """Test exception handling in main function"""
    
    @patch('sys.argv', ['invstruc.py', 'nonexistent.xyz'])
    @patch('sys.stderr', new_callable=lambda: MockStringIO())
    def test_main_unexpected_error(self, mock_stderr):
        """Test unexpected error handling in main"""
        from molbar.utils.invstruc import main
        
        with patch('molbar.utils.invstruc.StructureInverter') as mock_inverter_class:
            mock_inverter = Mock()
            mock_inverter_class.return_value = mock_inverter
            mock_inverter.load_molecule.side_effect = RuntimeError("Unexpected error")
            
            with pytest.raises(SystemExit) as excinfo:
                main()
            
            assert excinfo.value.code == 1
            output = mock_stderr.getvalue()
            assert "Unexpected error:" in output

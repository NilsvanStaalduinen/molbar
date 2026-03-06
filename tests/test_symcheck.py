"""
Comprehensive tests for the SymCheck utility and princax command-line tool.

This module provides testing for molecular symmetry checking functionality,
principal axis alignment, and the command-line interface.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from molbar.utils.symcheck import SymCheck, main


class TestSymCheckInitialization:
    """Test SymCheck initialization and basic properties."""
    
    def test_init_basic(self):
        """Test basic initialization with coordinates and masses."""
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        masses = np.array([12.0, 1.0])
        
        symcheck = SymCheck(coords, masses)
        
        assert symcheck.n_atoms == 2
        assert np.array_equal(symcheck.masses, masses)
        assert symcheck.threshold == 1.0  # default threshold
        assert symcheck.rotated_coords is not None
        assert symcheck.moments is not None
        assert symcheck.principal_axes is not None
    
    def test_init_with_threshold(self):
        """Test initialization with custom threshold."""
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        masses = np.array([12.0, 1.0])
        threshold = 1e-5
        
        symcheck = SymCheck(coords, masses, threshold=threshold)
        
        assert symcheck.threshold == threshold
    
    def test_init_coordinate_conversion(self):
        """Test that coordinates are properly converted to numpy array."""
        coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]  # List input
        masses = [12.0, 1.0]  # List input
        
        symcheck = SymCheck(coords, masses)
        
        assert isinstance(symcheck.coordinates, np.ndarray)
        assert isinstance(symcheck.masses, np.ndarray)
        assert symcheck.coordinates.dtype == np.float64
        assert symcheck.masses.dtype == np.float64


class TestSymCheckAlignment:
    """Test principal axis alignment functionality."""
    
    def test_return_aligned_coords(self):
        """Test that aligned coordinates are returned."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ])
        masses = np.array([12.0, 1.0, 16.0])
        
        symcheck = SymCheck(coords, masses)
        aligned = symcheck.return_aligned_coords()
        
        assert isinstance(aligned, np.ndarray)
        assert aligned.shape == (3, 3)
        # Check that coordinates are finite and reasonable
        assert np.all(np.isfinite(aligned))
    
    def test_symmetric_molecule_alignment(self):
        """Test alignment of a symmetric molecule (water-like)."""
        # Simple symmetric molecule: O at origin, H atoms symmetrically placed
        coords = np.array([
            [0.0, 0.0, 0.0],     # O
            [0.757, 0.587, 0.0], # H
            [-0.757, 0.587, 0.0] # H
        ])
        masses = np.array([16.0, 1.0, 1.0])
        
        symcheck = SymCheck(coords, masses)
        aligned = symcheck.return_aligned_coords()
        
        assert aligned.shape == (3, 3)
        assert np.all(np.isfinite(aligned))


class TestSymCheckSymmetryDetection:
    """Test symmetry detection methods."""
    
    def test_check_for_possible_chiral(self):
        """Test chiral molecule detection."""
        # Simple chiral-like molecule
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        masses = np.array([12.0, 1.0, 16.0, 19.0])
        
        symcheck = SymCheck(coords, masses)
        
        # Should not raise an exception
        symcheck.check_for_possible_chiral()
    
    def test_get_mask(self):
        """Test mask generation for Hungarian algorithm."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ])
        masses = np.array([12.0, 1.0])
        
        symcheck = SymCheck(coords, masses)
        mask = symcheck.get_mask()
        
        assert isinstance(mask, np.ndarray)
        assert mask.shape[0] == symcheck.n_atoms


class TestCommandLineInterface:
    """Test the command-line interface for princax."""
    
    @patch('molbar.molecule.molecule.Molecule')
    @patch('molbar.utils.printer.Printer')
    @patch('sys.argv', ['symcheck', 'test.xyz'])
    def test_main_basic(self, mock_printer, mock_molecule):
        """Test basic main function execution."""
        # Mock Molecule
        mock_mol = Mock()
        mock_mol.coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        mock_mol.elements = np.array(['C', 'H'])
        mock_mol.masses = np.array([12.0, 1.0])
        mock_molecule.return_value = mock_mol
        
        # Mock Printer
        mock_printer_instance = Mock()
        mock_printer.return_value = mock_printer_instance
        
        main()
        
        # Verify Molecule was called with correct parameter
        mock_molecule.assert_called_once_with(filepath='test.xyz')
        
        # Verify Printer was called
        mock_printer.assert_called_once()
        mock_printer_instance.print.assert_called_once()
    
    @patch('molbar.molecule.molecule.Molecule')
    @patch('molbar.utils.printer.Printer')
    @patch('sys.argv', ['symcheck', '--replace', 'test.xyz'])
    def test_main_replace_option(self, mock_printer, mock_molecule):
        """Test main function with replace option."""
        # Mock Molecule
        mock_mol = Mock()
        mock_mol.coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        mock_mol.elements = np.array(['C', 'H'])
        mock_mol.masses = np.array([12.0, 1.0])
        mock_molecule.return_value = mock_mol
        
        # Mock Printer
        mock_printer_instance = Mock()
        mock_printer.return_value = mock_printer_instance
        
        main()
        
        # Verify Molecule was called
        mock_molecule.assert_called_once_with(filepath='test.xyz')
        
        # Verify Printer was called with the same path (replace mode)
        call_args = mock_printer.call_args
        assert call_args[1]['path'] == 'test.xyz'
    
    @patch('molbar.molecule.molecule.Molecule')
    @patch('molbar.utils.printer.Printer')
    @patch('sys.argv', ['symcheck', '/path/to/molecule.xyz'])
    def test_main_output_filename_generation(self, mock_printer, mock_molecule):
        """Test that output filename is correctly generated."""
        # Mock Molecule
        mock_mol = Mock()
        mock_mol.coordinates = np.array([[0.0, 0.0, 0.0]])
        mock_mol.elements = np.array(['C'])
        mock_mol.masses = np.array([12.0])
        mock_molecule.return_value = mock_mol
        
        # Mock Printer
        mock_printer_instance = Mock()
        mock_printer.return_value = mock_printer_instance
        
        main()
        
        # Verify output path is correctly generated
        call_args = mock_printer.call_args
        expected_path = '/path/to/molecule_aligned.xyz'
        assert call_args[1]['path'] == expected_path

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_single_atom_molecule(self):
        """Test handling of single atom molecule."""
        coords = np.array([[0.0, 0.0, 0.0]])
        masses = np.array([12.0])
        
        # Should not raise an exception
        symcheck = SymCheck(coords, masses)
        aligned = symcheck.return_aligned_coords()
        
        assert aligned.shape == (1, 3)
        assert np.allclose(aligned, coords, atol=1e-10)
    
    def test_linear_molecule(self):
        """Test handling of linear molecule."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0]
        ])
        masses = np.array([12.0, 16.0, 12.0])
        
        # Should not raise an exception
        symcheck = SymCheck(coords, masses)
        aligned = symcheck.return_aligned_coords()
        
        assert aligned.shape == (3, 3)
        assert np.all(np.isfinite(aligned))
    
    def test_zero_mass_handling(self):
        """Test that zero masses don't break the calculation."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ])
        masses = np.array([12.0, 0.0])  # Zero mass for second atom
        
        # Should handle gracefully (might give warnings but shouldn't crash)
        symcheck = SymCheck(coords, masses)
        aligned = symcheck.return_aligned_coords()
        
        assert aligned.shape == (2, 3)
"""
Unit tests for the enhanced Molecule class.

This module contains comprehensive unit tests covering all functionality
of the Molecule class, including initialization, validation, file loading,
error handling, and molecular property calculations.
"""

import pytest
import numpy as np
import tempfile
import os
from unittest.mock import patch, MagicMock

from molbar.molecule.molecule import (
    Molecule, 
    MoleculeError, 
    InvalidMoleculeError, 
    FileLoadError
)


class TestMoleculeExceptions:
    """Test custom exception classes."""
    
    def test_molecule_error_hierarchy(self):
        """Test that exception hierarchy is correct."""
        assert issubclass(InvalidMoleculeError, MoleculeError)
        assert issubclass(FileLoadError, MoleculeError)
        assert issubclass(MoleculeError, Exception)
    
    def test_exception_messages(self):
        """Test that exceptions can be created with messages."""
        msg = "Test error message"
        
        molecule_error = MoleculeError(msg)
        assert str(molecule_error) == msg
        
        invalid_error = InvalidMoleculeError(msg)
        assert str(invalid_error) == msg
        
        file_error = FileLoadError(msg)
        assert str(file_error) == msg


class TestMoleculeInitialization:
    """Test Molecule initialization methods."""
    
    def test_init_with_coordinates_and_elements(self):
        """Test creating molecule with coordinates and elements."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        assert mol.n_atoms == 2
        assert np.array_equal(mol.coordinates, np.array(coordinates))
        assert np.array_equal(mol.elements, np.array(elements))
        assert mol.total_charge == 0
        assert mol.filepath is None
    
    def test_init_with_numpy_arrays(self):
        """Test creating molecule with numpy arrays."""
        coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        elements = np.array(['C', 'H'])
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        assert mol.n_atoms == 2
        assert np.array_equal(mol.coordinates, coordinates)
        assert np.array_equal(mol.elements, elements)
    
    def test_init_with_atomic_numbers(self):
        """Test creating molecule with atomic numbers instead of symbols."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = [6, 1]  # Carbon and Hydrogen
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        assert mol.n_atoms == 2
        assert np.array_equal(mol.elements, np.array(['C', 'H']))
    
    def test_init_with_charge(self):
        """Test creating molecule with non-zero charge."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        charge = -1
        
        mol = Molecule(coordinates=coordinates, elements=elements, total_charge=charge)
        
        assert mol.total_charge == charge
    
    def test_init_no_input_raises_error(self):
        """Test that initialization without input raises error."""
        with pytest.raises(InvalidMoleculeError, match="Must provide either a filepath"):
            Molecule()
    
    def test_init_only_coordinates_raises_error(self):
        """Test that providing only coordinates raises error."""
        coordinates = [[0.0, 0.0, 0.0]]
        
        with pytest.raises(InvalidMoleculeError, match="Must provide either a filepath"):
            Molecule(coordinates=coordinates)
    
    def test_init_only_elements_raises_error(self):
        """Test that providing only elements raises error."""
        elements = ['C']
        
        with pytest.raises(InvalidMoleculeError, match="Must provide either a filepath"):
            Molecule(elements=elements)


class TestMoleculeValidation:
    """Test validation methods."""
    
    def test_validate_total_charge_valid(self):
        """Test charge validation with valid integers."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        
        # Test various valid charges
        for charge in [-2, -1, 0, 1, 2]:
            mol = Molecule(coordinates=coordinates, elements=elements, total_charge=charge)
            assert mol.total_charge == charge
    
    def test_validate_total_charge_invalid(self):
        """Test charge validation with invalid values."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        
        # Test various invalid charges
        invalid_charges = [1.5, 'zero', None, [1]]
        
        for charge in invalid_charges:
            with pytest.raises(InvalidMoleculeError, match="Total charge must be an integer"):
                Molecule(coordinates=coordinates, elements=elements, total_charge=charge)
    
    def test_validate_coordinates_shape(self):
        """Test coordinate validation for various shapes."""
        # Test invalid dimensions - this should fail length check first
        with pytest.raises(InvalidMoleculeError, match="must have the same length"):
            Molecule(coordinates=[0.0, 0.0, 0.0], elements=['C', 'H'])
        
        # Test wrong number of coordinate dimensions (2D instead of 3D)
        with pytest.raises(InvalidMoleculeError, match="Coordinates must have 3 dimensions"):
            Molecule(coordinates=[[0.0, 0.0], [1.0, 1.0]], elements=['C', 'H'])
    
    def test_validate_coordinates_values(self):
        """Test coordinate validation for invalid values."""
        elements = ['C']
        
        # Test NaN values
        with pytest.raises(InvalidMoleculeError, match="Coordinates contain NaN or infinite values"):
            Molecule(coordinates=[[np.nan, 0.0, 0.0]], elements=elements)
        
        # Test infinite values
        with pytest.raises(InvalidMoleculeError, match="Coordinates contain NaN or infinite values"):
            Molecule(coordinates=[[np.inf, 0.0, 0.0]], elements=elements)
    
    def test_validate_elements_length_mismatch(self):
        """Test validation with mismatched coordinate and element lengths."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C']  # Only one element for two coordinates
        
        with pytest.raises(InvalidMoleculeError, match="must have the same length"):
            Molecule(coordinates=coordinates, elements=elements)
    
    def test_validate_empty_molecule(self):
        """Test validation with empty coordinates/elements."""
        with pytest.raises(InvalidMoleculeError, match="Cannot create molecule with zero atoms"):
            Molecule(coordinates=[], elements=[])
    
    def test_validate_invalid_elements(self):
        """Test validation with invalid element symbols."""
        coordinates = [[0.0, 0.0, 0.0]]
        
        # Test invalid element symbol
        with pytest.raises(InvalidMoleculeError, match="Invalid elements found"):
            Molecule(coordinates=coordinates, elements=['Zz'])
    
    def test_validate_invalid_atomic_numbers(self):
        """Test validation with invalid atomic numbers."""
        coordinates = [[0.0, 0.0, 0.0]]
        
        # Test atomic number too high
        with pytest.raises(InvalidMoleculeError, match="Invalid atomic number found"):
            Molecule(coordinates=coordinates, elements=[999])


class TestMoleculeFileLoading:
    """Test file loading functionality."""
    
    def create_temp_xyz_file(self, content):
        """Helper to create temporary XYZ file."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write(content)
        temp_file.close()
        return temp_file.name
    
    def test_load_from_valid_xyz_file(self):
        """Test loading from a valid XYZ file."""
        xyz_content = """2
Water molecule
O    0.0000    0.0000    0.0000
H    0.7572    0.0000    0.5865
"""
        filepath = self.create_temp_xyz_file(xyz_content)
        
        try:
            mol = Molecule(filepath=filepath)
            assert mol.n_atoms == 2
            assert mol.elements[0] == 'O'
            assert mol.elements[1] == 'H'
            assert mol.filepath == filepath
        finally:
            os.unlink(filepath)
    
    def test_load_from_nonexistent_file(self):
        """Test loading from non-existent file raises error."""
        with pytest.raises(FileLoadError, match="Molecular structure file not found"):
            Molecule(filepath="/nonexistent/file.xyz")
    
    def test_load_from_directory(self):
        """Test loading from directory instead of file raises error."""
        temp_dir = tempfile.mkdtemp()
        
        try:
            with pytest.raises(FileLoadError, match="Path is not a file"):
                Molecule(filepath=temp_dir)
        finally:
            os.rmdir(temp_dir)
    
    def test_load_with_empty_filepath(self):
        """Test loading with empty filepath raises error."""
        with pytest.raises(InvalidMoleculeError, match="Filepath must be a non-empty string"):
            Molecule(filepath="")
        
        with pytest.raises(InvalidMoleculeError, match="Filepath must be a non-empty string"):
            Molecule(filepath="   ")  # Only whitespace
    
    def test_load_with_non_string_filepath(self):
        """Test loading with non-string filepath raises error."""
        with pytest.raises(InvalidMoleculeError, match="Filepath must be a non-empty string"):
            Molecule(filepath=123)
    
    @patch('molbar.molecule.molecule.read')
    def test_load_file_parsing_error(self, mock_read):
        """Test handling of file parsing errors."""
        mock_read.side_effect = Exception("Parse error")
        
        xyz_content = "invalid content"
        filepath = self.create_temp_xyz_file(xyz_content)
        
        try:
            with pytest.raises(FileLoadError, match="Could not parse molecular structure file"):
                Molecule(filepath=filepath)
        finally:
            os.unlink(filepath)
    
    @patch('molbar.molecule.molecule.read')
    def test_load_empty_molecule_file(self, mock_read):
        """Test loading file with no atoms."""
        mock_molecule = MagicMock()
        mock_molecule.get_chemical_symbols.return_value = []
        mock_molecule.get_positions.return_value = np.array([])
        mock_read.return_value = mock_molecule
        
        xyz_content = "0\nEmpty molecule\n"
        filepath = self.create_temp_xyz_file(xyz_content)
        
        try:
            with pytest.raises(InvalidMoleculeError, match="No atoms found in file"):
                Molecule(filepath=filepath)
        finally:
            os.unlink(filepath)


class TestMoleculeProperties:
    """Test molecular property calculations."""
    
    def test_get_formula(self):
        """Test molecular formula calculation."""
        # Simple molecule
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        assert mol.get_formula() == "CH"
        
        # More complex molecule (methane)
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 
                      [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
        elements = ['C', 'H', 'H', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        assert mol.get_formula() == "CH4"
        
        # Water
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        elements = ['O', 'H', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        assert mol.get_formula() == "H2O"
    
    def test_get_total_mass(self):
        """Test total molecular mass calculation."""
        # Simple molecule (approximately C + H masses)
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Check that mass is reasonable (C ~12, H ~1)
        total_mass = mol.get_total_mass()
        assert isinstance(total_mass, float)
        assert 10 < total_mass < 15  # Approximate range
    
    def test_get_center_of_mass(self):
        """Test center of mass calculation."""
        # Symmetric molecule should have center of mass at origin
        coordinates = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
        elements = ['C', 'C']  # Same mass atoms
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        com = mol.get_center_of_mass()
        assert len(com) == 3
        assert abs(com[0]) < 1e-10  # Should be very close to 0
        assert abs(com[1]) < 1e-10
        assert abs(com[2]) < 1e-10
    
    def test_molecular_attributes(self):
        """Test that molecular attributes are properly set."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Test basic attributes
        assert hasattr(mol, 'atomic_numbers')
        assert hasattr(mol, 'masses')
        assert hasattr(mol, 'is_metal')
        assert hasattr(mol, 'metal_atoms')
        
        # Test array shapes
        assert len(mol.atomic_numbers) == 2
        assert len(mol.masses) == 2
        assert mol.rigidity_matrix.shape == (2, 2)
        assert mol.bo_matrix.shape == (2, 2)


class TestMoleculeRepresentation:
    """Test string representations of Molecule."""
    
    def test_repr(self):
        """Test __repr__ method."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements, total_charge=1)
        
        repr_str = repr(mol)
        assert "Molecule(" in repr_str
        assert "n_atoms=2" in repr_str
        assert "formula='CH'" in repr_str
        assert "charge=1" in repr_str
    
    def test_str(self):
        """Test __str__ method."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'H']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        str_repr = str(mol)
        assert "Molecule with 2 atoms" in str_repr
        assert "(CH)" in str_repr


class TestMoleculeLegacyMethods:
    """Test legacy methods for backward compatibility."""
    
    def test_from_file_method(self):
        """Test deprecated _from_file method."""
        xyz_content = """2
Water molecule
O    0.0000    0.0000    0.0000
H    0.7572    0.0000    0.5865
"""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write(xyz_content)
        temp_file.close()
        
        try:
            mol = Molecule(coordinates=[[0.0, 0.0, 0.0]], elements=['H'])  # Dummy molecule
            
            # Test legacy method - the warning goes to the logger, not warnings module
            n_atoms, coordinates, elements = mol._from_file(temp_file.name)
            
            # Check return values
            assert n_atoms == 2
            assert len(coordinates) == 2
            assert len(elements) == 2
            assert elements == ['O', 'H']
            
        finally:
            os.unlink(temp_file.name)


class TestMoleculeConstraints:
    """Test constraint-related attributes."""
    
    def test_constraint_initialization(self):
        """Test that constraint lists are properly initialized."""
        coordinates = [[0.0, 0.0, 0.0]]
        elements = ['C']
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        assert hasattr(mol, 'bond_constraints')
        assert hasattr(mol, 'angle_constraints')
        assert hasattr(mol, 'dihedral_constraints')
        assert hasattr(mol, 'input_dihedral')
        assert hasattr(mol, 'fragments')
        
        assert isinstance(mol.bond_constraints, list)
        assert isinstance(mol.angle_constraints, list)
        assert isinstance(mol.dihedral_constraints, list)
        assert isinstance(mol.input_dihedral, list)
        assert isinstance(mol.fragments, dict)
        
        # Should be empty initially
        assert len(mol.bond_constraints) == 0
        assert len(mol.angle_constraints) == 0
        assert len(mol.dihedral_constraints) == 0
        assert len(mol.input_dihedral) == 0
        assert len(mol.fragments) == 0


@pytest.fixture
def sample_molecule():
    """Fixture providing a sample molecule for testing."""
    coordinates = [
        [0.0, 0.0, 0.0],    # Carbon
        [1.0, 0.0, 0.0],    # Hydrogen
        [-1.0, 0.0, 0.0],   # Hydrogen
        [0.0, 1.0, 0.0],    # Hydrogen
        [0.0, -1.0, 0.0]    # Hydrogen
    ]
    elements = ['C', 'H', 'H', 'H', 'H']
    return Molecule(coordinates=coordinates, elements=elements)


class TestMoleculeIntegration:
    """Integration tests using the sample molecule fixture."""
    
    def test_full_molecule_creation(self, sample_molecule):
        """Test complete molecule creation and properties."""
        mol = sample_molecule
        
        # Basic properties
        assert mol.n_atoms == 5
        assert mol.get_formula() == "CH4"
        assert mol.total_charge == 0
        
        # Molecular properties
        assert mol.get_total_mass() > 0
        com = mol.get_center_of_mass()
        assert len(com) == 3
        
        # String representations
        assert "CH4" in str(mol)
        assert "n_atoms=5" in repr(mol)
    
    def test_atomic_properties_consistency(self, sample_molecule):
        """Test that atomic properties are consistent."""
        mol = sample_molecule
        
        # All arrays should have same length as n_atoms
        assert len(mol.atomic_numbers) == mol.n_atoms
        assert len(mol.masses) == mol.n_atoms
        assert len(mol.is_metal) == mol.n_atoms
        
        # Carbon should be first atom
        assert mol.elements[0] == 'C'
        assert mol.atomic_numbers[0] == 6  # Carbon atomic number
        
        # Hydrogens should be rest
        for i in range(1, 5):
            assert mol.elements[i] == 'H'
            assert mol.atomic_numbers[i] == 1  # Hydrogen atomic number
    
    def test_metal_atom_detection(self):
        """Test metal atom detection."""
        # Create molecule with a metal
        coordinates = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        elements = ['Fe', 'C']  # Iron and Carbon
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Iron should be detected as metal
        assert len(mol.metal_atoms) == 1
        assert mol.metal_atoms[0] == 0  # First atom (Fe)
        assert mol.is_metal[0] == 1  # Iron is metal
        assert mol.is_metal[1] == 0  # Carbon is not metal

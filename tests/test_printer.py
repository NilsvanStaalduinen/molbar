"""
Comprehensive tests for the Printer utility.

This module provides extensive testing for the molecular structure printing functionality,
including file output, formatting, and error handling.
"""

import numpy as np
import tempfile
import os

from molbar.utils.printer import Printer


class TestPrinterInitialization:
    """Test Printer initialization and basic properties."""
    
    def test_init_with_n_atoms(self):
        """Test initialization with explicit n_atoms."""
        coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        elements = np.array(['C', 'H'])
        
        printer = Printer(
            n_atoms=2,
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        assert printer.n_atoms == 2
        assert printer.energy == -40.5
        np.testing.assert_array_equal(printer.coordinates, coordinates)
        np.testing.assert_array_equal(printer.elements, elements)
        assert printer.path == "/tmp/test.xyz"
        assert printer.edit_mode == "w"
    
    def test_init_without_n_atoms(self):
        """Test initialization with n_atoms=None (derived from coordinates)."""
        coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        elements = np.array(['C', 'H', 'O'])
        
        printer = Printer(
            n_atoms=None,
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        assert printer.n_atoms == 3  # Derived from coordinates length
        assert printer.energy == -40.5
        np.testing.assert_array_equal(printer.coordinates, coordinates)
        np.testing.assert_array_equal(printer.elements, elements)
        assert printer.path == "/tmp/test.xyz"
        assert printer.edit_mode == "w"
    
    def test_init_with_update_false(self):
        """Test initialization with update=False (write mode)."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        printer = Printer(
            n_atoms=1,
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz",
            update=False
        )
        
        assert printer.edit_mode == "w"
    
    def test_init_with_update_true(self):
        """Test initialization with update=True (append mode)."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        printer = Printer(
            n_atoms=1,
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz",
            update=True
        )
        
        assert printer.edit_mode == "a"


class TestPrinterOutput:
    """Test Printer output functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.089, 0.0, 0.0],
            [-0.363, 1.026, 0.0],
            [-0.363, -0.513, 0.889]
        ])
        self.elements = np.array(['C', 'H', 'H', 'H'])
        self.energy = -40.5
    
    def test_print_basic_xyz_file(self):
        """Test basic XYZ file printing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=4,
                energy=self.energy,
                coordinates=self.coordinates,
                elements=self.elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "4"
            assert lines[1].strip() == "energy: -40.5"
            assert "C" in lines[2] and "0.000000000000" in lines[2]
            assert "H" in lines[3] and "1.089000000000" in lines[3]
            assert len(lines) == 6  # 4 atoms + 2 header lines
            
        finally:
            os.unlink(temp_path)
    
    def test_print_with_n_atoms_none(self):
        """Test printing with n_atoms=None."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=None,  # Should derive from coordinates
                energy=self.energy,
                coordinates=self.coordinates,
                elements=self.elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "4"  # Correctly derived n_atoms
            assert lines[1].strip() == "energy: -40.5"
            assert len(lines) == 6
            
        finally:
            os.unlink(temp_path)
    
    def test_print_single_atom(self):
        """Test printing single atom molecule."""
        coordinates = np.array([[0.0, 0.0, 0.0]])
        elements = np.array(['He'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-2.9,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "1"
            assert lines[1].strip() == "energy: -2.9"
            assert "He" in lines[2]
            assert len(lines) == 3
            
        finally:
            os.unlink(temp_path)
    
    def test_print_with_negative_coordinates(self):
        """Test printing with negative coordinates."""
        coordinates = np.array([[-1.5, -2.3, -0.8]])
        elements = np.array(['N'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-54.4,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                content = f.read()
            
            assert "-1.500000000000" in content
            assert "-2.300000000000" in content
            assert "-0.800000000000" in content
            
        finally:
            os.unlink(temp_path)
    
    def test_print_with_zero_energy(self):
        """Test printing with zero energy."""
        coordinates = np.array([[0.0, 0.0, 0.0]])
        elements = np.array(['H'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=0.0,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[1].strip() == "energy: 0.0"
            
        finally:
            os.unlink(temp_path)
    
    def test_print_append_mode(self):
        """Test printing in append mode."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
            # Write initial content
            f.write("Initial content\n")
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path,
                update=True  # Append mode
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                content = f.read()
            
            assert "Initial content" in content
            assert "energy: -40.5" in content
            
        finally:
            os.unlink(temp_path)
    
    def test_print_overwrite_mode(self):
        """Test printing in overwrite mode."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
            # Write initial content
            f.write("Initial content\n")
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path,
                update=False  # Overwrite mode
            )
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                content = f.read()
            
            assert "Initial content" not in content
            assert "energy: -40.5" in content
            
        finally:
            os.unlink(temp_path)


class TestPrinterFormatting:
    """Test Printer formatting and precision."""
    
    def test_coordinate_precision(self):
        """Test coordinate formatting precision."""
        coordinates = np.array([[1.123456789012345, 2.987654321098765, 3.555555555555555]])
        elements = np.array(['C'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check precision
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            coord_line = lines[2]
            # Check that coordinates are formatted to 12 decimal places
            assert "1.123456789012" in coord_line
            assert "2.987654321099" in coord_line
            assert "3.555555555556" in coord_line
            
        finally:
            os.unlink(temp_path)
    
    def test_element_formatting(self):
        """Test element symbol formatting."""
        coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        elements = np.array(['C', 'Br'])  # Different length elements
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=2,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check formatting
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            # Check that elements are left-aligned in 4-character field
            assert lines[2].startswith('C   ')
            assert lines[3].startswith('Br  ')
            
        finally:
            os.unlink(temp_path)
    
    def test_large_molecule_formatting(self):
        """Test formatting for larger molecules."""
        n_atoms = 10
        coordinates = np.random.rand(n_atoms, 3) * 10  # Random coordinates
        elements = np.array(['C', 'H', 'O', 'N', 'P', 'S', 'Cl', 'Br', 'I', 'F'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=n_atoms,
                energy=-1000.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check structure
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "10"
            assert lines[1].strip() == "energy: -1000.5"
            assert len(lines) == 12  # 10 atoms + 2 header lines
            
            # Check that all atoms are formatted correctly
            for i in range(2, 12):
                parts = lines[i].split()
                assert len(parts) == 4  # Element + 3 coordinates
                assert parts[0] in elements
                
        finally:
            os.unlink(temp_path)


class TestPrinterEdgeCases:
    """Test Printer edge cases and error conditions."""
    
    def test_empty_coordinates(self):
        """Test with empty coordinates array."""
        coordinates = np.array([]).reshape(0, 3)
        elements = np.array([])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=None,  # Should derive 0 from empty coordinates
                energy=0.0,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            assert printer.n_atoms == 0
            
            printer.print()
            
            # Read the file and check contents
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "0"
            assert lines[1].strip() == "energy: 0.0"
            assert len(lines) == 2  # Only header lines
            
        finally:
            os.unlink(temp_path)
    
    def test_inconsistent_n_atoms_and_coordinates(self):
        """Test with inconsistent n_atoms and coordinates length."""
        coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        elements = np.array(['C', 'H'])
        
        # n_atoms doesn't match coordinates length
        printer = Printer(
            n_atoms=5,  # Inconsistent with coordinates length (2)
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        # Should use the provided n_atoms value (for backward compatibility)
        assert printer.n_atoms == 5
    
    def test_very_large_coordinates(self):
        """Test with very large coordinate values."""
        coordinates = np.array([[1e10, -1e10, 1e15]])
        elements = np.array(['C'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check that large numbers are handled
            with open(temp_path, 'r') as f:
                content = f.read()
            
            assert "10000000000.000000000000" in content
            assert "-10000000000.000000000000" in content
            
        finally:
            os.unlink(temp_path)
    
    def test_very_small_coordinates(self):
        """Test with very small coordinate values."""
        coordinates = np.array([[1e-10, -1e-15, 0.0]])
        elements = np.array(['H'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read the file and check that small numbers are handled
            with open(temp_path, 'r') as f:
                content = f.read()
            
            assert "0.000000000100" in content
            assert "0.000000000000" in content
            
        finally:
            os.unlink(temp_path)
    
    def test_path_with_spaces(self):
        """Test with file path containing spaces."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            # Create a path with spaces
            temp_dir = tempfile.mkdtemp()
            temp_path = os.path.join(temp_dir, "test file with spaces.xyz")
        
        try:
            printer = Printer(
                n_atoms=1,
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Check that file was created successfully
            assert os.path.exists(temp_path)
            
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "1"
            assert lines[1].strip() == "energy: -40.5"
            
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            os.rmdir(temp_dir)


class TestPrinterIntegration:
    """Test Printer integration scenarios."""
    
    def test_methane_molecule(self):
        """Test printing methane molecule (CH4)."""
        coordinates = np.array([
            [0.000, 0.000, 0.000],
            [0.629, 0.629, 0.629],
            [-0.629, -0.629, 0.629],
            [-0.629, 0.629, -0.629],
            [0.629, -0.629, -0.629]
        ])
        elements = np.array(['C', 'H', 'H', 'H', 'H'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=None,  # Derive from coordinates
                energy=-40.5,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read and validate the output
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "5"
            assert "energy: -40.5" in lines[1]
            assert "C" in lines[2] and "0.000000000000" in lines[2]
            assert all("H" in lines[i] for i in range(3, 7))
            assert len(lines) == 7
            
        finally:
            os.unlink(temp_path)
    
    def test_multiple_molecules_append(self):
        """Test printing multiple molecules in append mode."""
        # First molecule
        coords1 = np.array([[0.0, 0.0, 0.0]])
        elements1 = np.array(['H'])
        
        # Second molecule  
        coords2 = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        elements2 = np.array(['C', 'O'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            # Print first molecule
            printer1 = Printer(
                n_atoms=1,
                energy=-0.5,
                coordinates=coords1,
                elements=elements1,
                path=temp_path,
                update=False  # Overwrite
            )
            printer1.print()
            
            # Print second molecule (append)
            printer2 = Printer(
                n_atoms=2,
                energy=-113.0,
                coordinates=coords2,
                elements=elements2,
                path=temp_path,
                update=True  # Append
            )
            printer2.print()
            
            # Read and validate the output
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            # Should contain both molecules
            assert "1" in lines[0]  # First molecule
            assert "energy: -0.5" in lines[1]
            assert "H" in lines[2]
            assert "2" in lines[3]  # Second molecule
            assert "energy: -113.0" in lines[4]
            assert "C" in lines[5]
            assert "O" in lines[6]
            assert len(lines) == 7
            
        finally:
            os.unlink(temp_path)
    
    def test_complex_molecule_with_all_elements(self):
        """Test printing a complex molecule with various elements."""
        coordinates = np.array([
            [0.0, 0.0, 0.0],     # C
            [1.4, 0.0, 0.0],     # N
            [2.0, 1.2, 0.0],     # O
            [3.4, 1.2, 0.0],     # P
            [4.0, 0.0, 0.0],     # S
            [5.4, 0.0, 0.0],     # Cl
            [0.0, -1.1, 0.0],    # Br
            [1.4, -1.1, 0.0]     # I
        ])
        elements = np.array(['C', 'N', 'O', 'P', 'S', 'Cl', 'Br', 'I'])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            temp_path = f.name
        
        try:
            printer = Printer(
                n_atoms=None,
                energy=-1500.75,
                coordinates=coordinates,
                elements=elements,
                path=temp_path
            )
            
            printer.print()
            
            # Read and validate the output
            with open(temp_path, 'r') as f:
                lines = f.readlines()
            
            assert lines[0].strip() == "8"
            assert "energy: -1500.75" in lines[1]
            
            # Check that all elements are present
            content = ''.join(lines[2:])
            for element in elements:
                assert element in content
            
            assert len(lines) == 10  # 8 atoms + 2 header
            
        finally:
            os.unlink(temp_path)


class TestPrinterBackwardCompatibility:
    """Test backward compatibility of API changes."""
    
    def test_existing_api_still_works(self):
        """Test that existing API with explicit n_atoms still works."""
        coordinates = np.array([[1.0, 2.0, 3.0]])
        elements = np.array(['C'])
        
        # This should work exactly as before
        printer = Printer(
            n_atoms=1,
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        assert printer.n_atoms == 1
        assert printer.energy == -40.5
        assert printer.edit_mode == "w"
    
    def test_n_atoms_takes_precedence_when_provided(self):
        """Test that when n_atoms is provided, it takes precedence."""
        coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # 2 atoms
        elements = np.array(['C', 'H'])
        
        # Explicitly provide different n_atoms (for backward compatibility)
        printer = Printer(
            n_atoms=3,  # Different from coordinates length
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        # Should use the explicit value
        assert printer.n_atoms == 3
    
    def test_new_api_with_none_works(self):
        """Test that new API with n_atoms=None works correctly."""
        coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        elements = np.array(['C', 'H'])
        
        printer = Printer(
            n_atoms=None,  # Should derive from coordinates
            energy=-40.5,
            coordinates=coordinates,
            elements=elements,
            path="/tmp/test.xyz"
        )
        
        assert printer.n_atoms == 2  # Derived from coordinates length

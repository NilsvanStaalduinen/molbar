"""
Comprehensive tests for the MolecularSlicer utility.

This module provides extensive testing for molecular slicing functionality,
including atom extraction, MolBar computation, and fragment analysis.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import ase.io
from ase import Atoms

from molbar.utils.mbslice import (
    MolecularSlicer,
    slice_structure_simple,
    get_connected_components,
    main
)


class TestGetConnectedComponents:
    """Test the connected components graph algorithm."""
    
    def test_single_fragment(self):
        """Test a single connected fragment."""
        # Create a simple chain: 0-1-2-3
        cn_matrix = np.array([
            [False, True, False, False],
            [True, False, True, False],
            [False, True, False, True],
            [False, False, True, False]
        ])
        
        fragments = get_connected_components(cn_matrix)
        assert len(fragments) == 1
        assert sorted(fragments[0]) == [0, 1, 2, 3]
    
    def test_multiple_fragments(self):
        """Test multiple disconnected fragments."""
        # Two fragments: 0-1 and 2-3
        cn_matrix = np.array([
            [False, True, False, False],
            [True, False, False, False],
            [False, False, False, True],
            [False, False, True, False]
        ])
        
        fragments = get_connected_components(cn_matrix)
        assert len(fragments) == 2
        sorted_fragments = [sorted(f) for f in sorted(fragments, key=lambda x: min(x))]
        assert sorted_fragments[0] == [0, 1]
        assert sorted_fragments[1] == [2, 3]
    
    def test_isolated_atoms(self):
        """Test all atoms isolated."""
        cn_matrix = np.array([
            [False, False, False],
            [False, False, False],
            [False, False, False]
        ])
        
        fragments = get_connected_components(cn_matrix)
        assert len(fragments) == 3
    
    def test_fully_connected(self):
        """Test fully connected graph."""
        cn_matrix = np.array([
            [False, True, True],
            [True, False, True],
            [True, True, False]
        ])
        
        fragments = get_connected_components(cn_matrix)
        assert len(fragments) == 1
        assert sorted(fragments[0]) == [0, 1, 2]


class TestMolecularSlicerInitialization:
    """Test MolecularSlicer initialization and basic properties."""
    
    def test_init_default(self):
        """Test default initialization."""
        slicer = MolecularSlicer()
        assert slicer.verbose is False
        assert slicer.original_structure is None
        assert slicer.extracted_structure is None
        assert slicer.indices is None
        assert slicer.molbar_result is None
        assert slicer.mode == "topo"
    
    def test_init_verbose(self):
        """Test initialization with verbose enabled."""
        slicer = MolecularSlicer(verbose=True)
        assert slicer.verbose is True
    
    def test_reset(self):
        """Test reset functionality."""
        slicer = MolecularSlicer()
        # Set some dummy data
        slicer.original_structure = Mock()
        slicer.extracted_structure = Mock()
        slicer.indices = np.array([1, 2, 3])
        slicer.molbar_result = "test_molbar"
        
        # Reset and verify
        slicer._reset()
        assert slicer.original_structure is None
        assert slicer.extracted_structure is None
        assert slicer.indices is None
        assert slicer.molbar_result is None


class TestStructureLoading:
    """Test structure loading functionality."""
    
    def create_test_structure(self):
        """Helper to create a simple test structure."""
        # Create methane molecule
        positions = np.array([
            [0.0, 0.0, 0.0],  # C
            [0.63, 0.63, 0.63],  # H
            [-0.63, -0.63, 0.63],  # H
            [-0.63, 0.63, -0.63],  # H
            [0.63, -0.63, -0.63]  # H
        ])
        atoms = Atoms('CH4', positions=positions)
        return atoms
    
    def test_load_structure_success(self):
        """Test successful structure loading."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = self.create_test_structure()
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer()
            loaded = slicer.load_structure(temp_file)
            
            assert slicer.original_structure is not None
            assert len(loaded) == 5
            assert loaded.get_chemical_formula() == 'CH4'
        finally:
            Path(temp_file).unlink()
    
    def test_load_structure_file_not_found(self):
        """Test loading non-existent file."""
        slicer = MolecularSlicer()
        with pytest.raises(FileNotFoundError):
            slicer.load_structure("/nonexistent/path/file.xyz")
    
    def test_load_structure_invalid_file(self):
        """Test loading invalid structure file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write("invalid content")
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer()
            with pytest.raises(ValueError, match="Failed to load structure"):
                slicer.load_structure(temp_file)
        finally:
            Path(temp_file).unlink()
    
    def test_load_structure_verbose(self, capsys):
        """Test verbose output during loading."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = self.create_test_structure()
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer(verbose=True)
            slicer.load_structure(temp_file)
            
            captured = capsys.readouterr()
            assert "Loaded structure from" in captured.out
            assert "Number of atoms: 5" in captured.out
        finally:
            Path(temp_file).unlink()


class TestIndexValidation:
    """Test index validation functionality."""
    
    def test_validate_indices_success(self):
        """Test valid indices."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        
        validated = slicer.validate_indices([1, 2, 3])
        np.testing.assert_array_equal(validated, np.array([0, 1, 2]))
    
    def test_validate_indices_empty(self):
        """Test empty indices list."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        
        with pytest.raises(ValueError, match="No indices provided"):
            slicer.validate_indices([])
    
    def test_validate_indices_no_structure(self):
        """Test validation without loaded structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure loaded"):
            slicer.validate_indices([1, 2, 3])
    
    def test_validate_indices_negative(self):
        """Test negative (invalid 1-based) indices."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        
        with pytest.raises(ValueError, match="Invalid indices"):
            slicer.validate_indices([0, 1, 2])
    
    def test_validate_indices_out_of_range(self):
        """Test out-of-range indices."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        
        with pytest.raises(ValueError, match="Indices out of range"):
            slicer.validate_indices([1, 2, 10])
    
    def test_validate_indices_duplicates(self):
        """Test duplicate indices."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        
        with pytest.raises(ValueError, match="Duplicate indices"):
            slicer.validate_indices([1, 2, 2, 3])


class TestAtomExtraction:
    """Test atom extraction functionality."""
    
    def create_test_structure(self):
        """Helper to create a test structure."""
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0]
        ])
        return Atoms('C2H3', positions=positions)
    
    def test_extract_atoms_success(self):
        """Test successful atom extraction."""
        slicer = MolecularSlicer()
        slicer.original_structure = self.create_test_structure()
        
        extracted = slicer.extract_atoms([1, 2, 3])
        
        assert len(extracted) == 3
        assert slicer.extracted_structure is not None
        np.testing.assert_array_equal(slicer.indices, np.array([0, 1, 2]))
    
    def test_extract_atoms_no_structure(self):
        """Test extraction without loaded structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure loaded"):
            slicer.extract_atoms([1, 2, 3])
    
    def test_extract_atoms_single(self):
        """Test extracting a single atom."""
        slicer = MolecularSlicer()
        slicer.original_structure = self.create_test_structure()
        
        extracted = slicer.extract_atoms([1])
        
        assert len(extracted) == 1
    
    def test_extract_atoms_all(self):
        """Test extracting all atoms."""
        slicer = MolecularSlicer()
        slicer.original_structure = self.create_test_structure()
        
        extracted = slicer.extract_atoms([1, 2, 3, 4, 5])
        
        assert len(extracted) == 5
    
    def test_extract_atoms_verbose(self, capsys):
        """Test verbose output during extraction."""
        slicer = MolecularSlicer(verbose=True)
        slicer.original_structure = self.create_test_structure()
        
        slicer.extract_atoms([1, 2, 3])
        
        captured = capsys.readouterr()
        assert "Validated" in captured.out
        assert "Extracted 3 atoms" in captured.out


class TestMolBarComputation:
    """Test MolBar computation functionality."""
    
    def create_simple_structure(self):
        """Helper to create a simple structure for testing."""
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        return Atoms('H2', positions=positions)
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_compute_molbar_topo_mode(self, mock_molbar):
        """Test MolBar computation in topo mode."""
        mock_molbar.return_value = "MOCK_MOLBAR_TOPO"
        
        slicer = MolecularSlicer()
        slicer.extracted_structure = self.create_simple_structure()
        
        result = slicer.compute_molbar(mode="topo")
        
        assert result == "MOCK_MOLBAR_TOPO"
        assert slicer.molbar_result == "MOCK_MOLBAR_TOPO"
        assert slicer.mode == "topo"
        mock_molbar.assert_called_once()
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_compute_molbar_mb_mode(self, mock_molbar):
        """Test MolBar computation in mb mode."""
        mock_molbar.return_value = "MOCK_MOLBAR_MB"
        
        slicer = MolecularSlicer()
        slicer.extracted_structure = self.create_simple_structure()
        
        result = slicer.compute_molbar(mode="mb")
        
        assert result == "MOCK_MOLBAR_MB"
        assert slicer.mode == "mb"
    
    def test_compute_molbar_no_structure(self):
        """Test computation without extracted structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure extracted"):
            slicer.compute_molbar()
    
    def test_compute_molbar_invalid_mode(self):
        """Test computation with invalid mode."""
        slicer = MolecularSlicer()
        slicer.extracted_structure = self.create_simple_structure()
        
        with pytest.raises(ValueError, match="Invalid mode"):
            slicer.compute_molbar(mode="invalid")


class TestExtractionInfo:
    """Test extraction information retrieval."""
    
    def test_get_extraction_info_no_structure(self):
        """Test info retrieval with no structure."""
        slicer = MolecularSlicer()
        info = slicer.get_extraction_info()
        
        assert info["status"] == "no_structure_loaded"
    
    def test_get_extraction_info_complete(self):
        """Test info retrieval with complete extraction."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('CH4', positions=np.random.rand(5, 3))
        slicer.indices = np.array([0, 1])
        slicer.extracted_structure = slicer.original_structure[[0, 1]]
        slicer.molbar_result = "TEST_MOLBAR"
        slicer.mode = "topo"
        
        info = slicer.get_extraction_info()
        
        assert info["original_atoms"] == 5
        assert info["original_formula"] == "CH4"
        np.testing.assert_array_equal(info["indices_1based"], np.array([1, 2]))
        np.testing.assert_array_equal(info["indices_0based"], np.array([0, 1]))
        assert info["extracted_atoms"] == 2
        assert info["mode"] == "topo"
        assert info["molbar_result"] == "TEST_MOLBAR"


class TestStructureSaving:
    """Test extracted structure saving functionality."""
    
    def test_save_extracted_structure_success(self):
        """Test successful structure saving."""
        slicer = MolecularSlicer()
        slicer.extracted_structure = Atoms('H2', positions=np.array([[0, 0, 0], [1, 0, 0]]))
        
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            temp_file = f.name
        
        try:
            slicer.save_extracted_structure(temp_file)
            assert Path(temp_file).exists()
            
            # Verify we can read it back
            loaded = ase.io.read(temp_file)
            assert len(loaded) == 2
        finally:
            Path(temp_file).unlink(missing_ok=True)
    
    def test_save_extracted_structure_no_structure(self):
        """Test saving without extracted structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure extracted"):
            slicer.save_extracted_structure("/tmp/test.xyz")
    
    def test_save_extracted_structure_different_format(self):
        """Test saving in different format."""
        slicer = MolecularSlicer()
        slicer.extracted_structure = Atoms('H2', positions=np.array([[0, 0, 0], [1, 0, 0]]))
        
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            temp_file = f.name
        
        try:
            slicer.save_extracted_structure(temp_file, format='xyz')
            assert Path(temp_file).exists()
        finally:
            Path(temp_file).unlink(missing_ok=True)


class TestSliceAndCompute:
    """Test the convenience slice_and_compute method."""
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_slice_and_compute_success(self, mock_molbar):
        """Test full slice and compute workflow."""
        mock_molbar.return_value = "RESULT_MOLBAR"
        
        # Create test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer()
            result = slicer.slice_and_compute(temp_file, [1, 2, 3], mode="topo")
            
            assert result == "RESULT_MOLBAR"
            assert slicer.original_structure is not None
            assert slicer.extracted_structure is not None
        finally:
            Path(temp_file).unlink()


class TestAnalyzeSubstructures:
    """Test multi-substructure analysis."""
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_analyze_substructures_multiple_groups(self, mock_molbar):
        """Test analyzing multiple substructures."""
        mock_molbar.side_effect = ["MOLBAR_1", "MOLBAR_2", "MOLBAR_3"]
        
        # Create test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('C5H5', positions=np.random.rand(10, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer()
            index_groups = [[1, 2], [3, 4, 5], [6, 7, 8, 9]]
            results = slicer.analyze_substructures(temp_file, index_groups, mode="topo")
            
            assert len(results) == 3
            assert "MOLBAR_1" in results.values()
            assert "MOLBAR_2" in results.values()
            assert "MOLBAR_3" in results.values()
        finally:
            Path(temp_file).unlink()


class TestAtomEnvironment:
    """Test atom environment extraction."""
    
    def create_linear_structure(self):
        """Create a linear structure for testing."""
        positions = np.array([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [6.0, 0.0, 0.0]
        ])
        return Atoms('H4', positions=positions)
    
    def test_get_atom_environment_radius(self):
        """Test environment extraction with radius."""
        slicer = MolecularSlicer()
        slicer.original_structure = self.create_linear_structure()
        
        # Get atoms within 2.5 Å of atom 1 (should include atoms 1 and 2)
        indices = slicer.get_atom_environment(center_index=1, radius=2.5)
        
        assert 1 in indices
        assert 2 in indices
        assert len(indices) >= 2
    
    def test_get_atom_environment_no_structure(self):
        """Test environment extraction without structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure loaded"):
            slicer.get_atom_environment(1, 3.0)
    
    def test_get_atom_environment_invalid_center(self):
        """Test environment extraction with invalid center."""
        slicer = MolecularSlicer()
        slicer.original_structure = self.create_linear_structure()
        
        with pytest.raises(ValueError, match="out of range"):
            slicer.get_atom_environment(center_index=100, radius=3.0)


class TestBondedFragment:
    """Test bonded fragment extraction."""
    
    @patch('molbar.utils.mbslice._define_coordination')
    def test_get_bonded_fragment(self, mock_define_coord):
        """Test bonded fragment extraction."""
        slicer = MolecularSlicer()
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [5.0, 0.0, 0.0]  # Disconnected
        ])
        slicer.original_structure = Atoms('H4', positions=positions)
        
        # Mock molecule with connectivity
        mock_molecule = Mock()
        mock_molecule.cn_matrix = np.array([
            [False, True, False, False],
            [True, False, True, False],
            [False, True, False, False],
            [False, False, False, False]
        ])
        slicer.molecule = mock_molecule
        
        indices = slicer.get_bonded_fragment(start_index=1)
        
        # Should get fragment containing atoms 0, 1, 2 (1-based: 1, 2, 3)
        assert 1 in indices
        assert 2 in indices
        assert 3 in indices
        assert 4 not in indices
    
    def test_get_bonded_fragment_no_structure(self):
        """Test fragment extraction without structure."""
        slicer = MolecularSlicer()
        
        with pytest.raises(ValueError, match="No structure loaded"):
            slicer.get_bonded_fragment(1)


class TestSimpleFunction:
    """Test the simple function interface."""
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_slice_structure_simple(self, mock_molbar):
        """Test the simple function interface."""
        mock_molbar.return_value = "SIMPLE_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            result = slice_structure_simple(temp_file, [1, 2, 3], mode="topo")
            assert result == "SIMPLE_MOLBAR"
        finally:
            Path(temp_file).unlink()


class TestCommandLineInterface:
    """Test the command line interface."""
    
    @patch('sys.argv', ['mbslice', 'test.xyz', '-i', '1', '2', '3'])
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_main_basic_indices(self, mock_molbar, capsys):
        """Test CLI with basic indices."""
        mock_molbar.return_value = "CLI_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-i', '1', '2', '3']):
                main()
            
            captured = capsys.readouterr()
            assert "CLI_MOLBAR" in captured.out
        finally:
            Path(temp_file).unlink()
    
    @patch('sys.argv', ['mbslice', 'test.xyz', '-i', '1', '2', '-m', 'mb'])
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_main_mb_mode(self, mock_molbar, capsys):
        """Test CLI with mb mode."""
        mock_molbar.return_value = "MB_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-i', '1', '2', '-m', 'mb']):
                main()
            
            captured = capsys.readouterr()
            assert "MB_MOLBAR" in captured.out
        finally:
            Path(temp_file).unlink()
    
    @patch('sys.argv', ['mbslice', 'nonexistent.xyz', '-i', '1', '2'])
    def test_main_file_not_found(self):
        """Test CLI with non-existent file."""
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1
    
    @patch('sys.argv', ['mbslice', 'test.xyz', '-i', '1', '100'])
    def test_main_invalid_indices(self):
        """Test CLI with invalid indices."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('H2', positions=np.random.rand(2, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-i', '1', '100']):
                with pytest.raises(SystemExit) as excinfo:
                    main()
                assert excinfo.value.code == 1
        finally:
            Path(temp_file).unlink()
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_main_with_output(self, mock_molbar):
        """Test CLI with output file."""
        mock_molbar.return_value = "OUTPUT_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as out_f:
            output_file = out_f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-i', '1', '2', '-o', output_file]):
                main()
            
            assert Path(output_file).exists()
            loaded = ase.io.read(output_file)
            assert len(loaded) == 2
        finally:
            Path(temp_file).unlink()
            Path(output_file).unlink(missing_ok=True)
    
    @patch('sys.argv', ['mbslice', 'test.xyz', '-e', '1', '3.0'])
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_main_environment_mode(self, mock_molbar, capsys):
        """Test CLI with environment extraction."""
        mock_molbar.return_value = "ENV_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            positions = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]])
            atoms = Atoms('H4', positions=positions)
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-e', '1', '3.0']):
                main()
            
            captured = capsys.readouterr()
            assert "ENV_MOLBAR" in captured.out
        finally:
            Path(temp_file).unlink()
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    @patch('molbar.utils.mbslice._define_coordination')
    def test_main_fragment_mode(self, mock_coord, mock_molbar, capsys):
        """Test CLI with fragment extraction."""
        mock_molbar.return_value = "FRAG_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('H4', positions=np.random.rand(4, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('sys.argv', ['mbslice', temp_file, '-f', '1']):
                # Need to mock the molecule's cn_matrix
                with patch.object(MolecularSlicer, 'get_bonded_fragment', return_value=[1, 2, 3]):
                    main()
            
            captured = capsys.readouterr()
            assert "FRAG_MOLBAR" in captured.out
        finally:
            Path(temp_file).unlink()


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_extract_single_atom_molbar(self):
        """Test MolBar computation for single atom."""
        slicer = MolecularSlicer()
        slicer.extracted_structure = Atoms('H', positions=np.array([[0, 0, 0]]))
        
        with patch('molbar.utils.mbslice.get_molbar_from_coordinates', return_value="SINGLE"):
            result = slicer.compute_molbar()
            assert result == "SINGLE"
    
    def test_large_molecule_slicing(self):
        """Test slicing from a large molecule."""
        slicer = MolecularSlicer()
        # Create a "large" molecule (100 atoms)
        slicer.original_structure = Atoms('H100', positions=np.random.rand(100, 3))
        
        # Extract a subset
        extracted = slicer.extract_atoms(list(range(1, 11)))
        assert len(extracted) == 10
    
    def test_non_contiguous_indices(self):
        """Test extraction with non-contiguous indices."""
        slicer = MolecularSlicer()
        slicer.original_structure = Atoms('H10', positions=np.random.rand(10, 3))
        
        extracted = slicer.extract_atoms([1, 3, 5, 7, 9])
        assert len(extracted) == 5


class TestVerboseOutput:
    """Test verbose output functionality."""
    
    def test_verbose_mode_throughout_workflow(self, capsys):
        """Test verbose output through complete workflow."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('CH4', positions=np.random.rand(5, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            with patch('molbar.utils.mbslice.get_molbar_from_coordinates', return_value="VERBOSE_MB"):
                slicer = MolecularSlicer(verbose=True)
                slicer.load_structure(temp_file)
                slicer.extract_atoms([1, 2, 3])
                slicer.compute_molbar()
                
                captured = capsys.readouterr()
                assert "Loaded structure" in captured.out
                assert "Validated" in captured.out
                assert "Extracted" in captured.out
                assert "Computing MolBar" in captured.out
        finally:
            Path(temp_file).unlink()


class TestIntegrationScenarios:
    """Test complete integration scenarios."""
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_full_workflow_with_save(self, mock_molbar):
        """Test complete workflow including save."""
        mock_molbar.return_value = "INTEGRATION_MOLBAR"
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('C2H6', positions=np.random.rand(8, 3))
            ase.io.write(f.name, atoms, format='xyz')
            input_file = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            output_file = f.name
        
        try:
            slicer = MolecularSlicer(verbose=False)
            slicer.load_structure(input_file)
            slicer.extract_atoms([1, 2, 3, 4])
            molbar = slicer.compute_molbar(mode="topo")
            slicer.save_extracted_structure(output_file)
            
            assert molbar == "INTEGRATION_MOLBAR"
            assert Path(output_file).exists()
            
            # Verify saved structure
            loaded = ase.io.read(output_file)
            assert len(loaded) == 4
        finally:
            Path(input_file).unlink()
            Path(output_file).unlink(missing_ok=True)
    
    @patch('molbar.utils.mbslice.get_molbar_from_coordinates')
    def test_multiple_extractions_same_structure(self, mock_molbar):
        """Test multiple extractions from same loaded structure."""
        mock_molbar.side_effect = ["MOLBAR_A", "MOLBAR_B", "MOLBAR_C"]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            atoms = Atoms('C5H5', positions=np.random.rand(10, 3))
            ase.io.write(f.name, atoms, format='xyz')
            temp_file = f.name
        
        try:
            slicer = MolecularSlicer()
            slicer.load_structure(temp_file)
            
            # First extraction
            slicer.extract_atoms([1, 2, 3])
            result1 = slicer.compute_molbar()
            
            # Second extraction
            slicer.extract_atoms([4, 5, 6])
            result2 = slicer.compute_molbar()
            
            # Third extraction
            slicer.extract_atoms([7, 8, 9])
            result3 = slicer.compute_molbar()
            
            assert result1 == "MOLBAR_A"
            assert result2 == "MOLBAR_B"
            assert result3 == "MOLBAR_C"
        finally:
            Path(temp_file).unlink()

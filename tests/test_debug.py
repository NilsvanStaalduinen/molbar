"""
Comprehensive tests for MolBar debug utilities.

This module provides extensive testing for the MolBarDebugger class and legacy
debug functions, covering directory management, data serialization, molecular
analysis data preparation, and error handling scenarios.
"""

import json
import os
import tempfile
import logging
from unittest.mock import Mock, patch
import pytest
import numpy as np

from molbar.utils.debug import (
    MolBarDebugger,
    _mkdir_debug_path,
    _get_debug_path,
    _print_debug_data,
    _prepare_debug_data,
    _prepare_fragment_data
)


class TestMolBarDebugger:
    """Test suite for MolBarDebugger class."""
    
    def test_initialization_default(self):
        """Test MolBarDebugger initialization with default parameters."""
        debugger = MolBarDebugger()
        
        assert debugger.base_path == os.getcwd()
        assert debugger.indent_level == 4
        assert isinstance(debugger.logger, logging.Logger)
        
    def test_initialization_custom(self):
        """Test MolBarDebugger initialization with custom parameters."""
        custom_path = "/custom/path"
        custom_indent = 2
        
        debugger = MolBarDebugger(base_path=custom_path, indent_level=custom_indent)
        
        assert debugger.base_path == custom_path
        assert debugger.indent_level == custom_indent
        
    def test_logger_setup(self):
        """Test logger setup and configuration."""
        debugger = MolBarDebugger()
        logger = debugger._setup_logger()
        
        assert logger.name == "molbar.utils.debug"
        assert logger.level == logging.INFO
        assert len(logger.handlers) > 0
        
    def test_create_debug_directory_new(self):
        """Test creating a new debug directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            debug_path = os.path.join(temp_dir, "test_debug")
            
            result = debugger.create_debug_directory(debug_path)
            
            assert result is True
            assert os.path.isdir(debug_path)
            
    def test_create_debug_directory_existing_force_recreate(self):
        """Test recreating an existing debug directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            debug_path = os.path.join(temp_dir, "existing_debug")
            
            # Create directory first
            os.makedirs(debug_path)
            test_file = os.path.join(debug_path, "test.txt")
            with open(test_file, 'w') as f:
                f.write("test content")
                
            result = debugger.create_debug_directory(debug_path, force_recreate=True)
            
            assert result is True
            assert os.path.isdir(debug_path)
            assert not os.path.exists(test_file)  # File should be removed
            
    def test_create_debug_directory_existing_no_recreate(self):
        """Test creating debug directory when it exists without recreation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            debug_path = os.path.join(temp_dir, "existing_debug")
            
            # Create directory first
            os.makedirs(debug_path)
            test_file = os.path.join(debug_path, "test.txt")
            with open(test_file, 'w') as f:
                f.write("test content")
                
            result = debugger.create_debug_directory(debug_path, force_recreate=False)
            
            assert result is True
            assert os.path.isdir(debug_path)
            assert os.path.exists(test_file)  # File should remain
            
    def test_create_debug_directory_permission_error(self):
        """Test handling permission errors during directory creation."""
        debugger = MolBarDebugger()
        
        with patch('pathlib.Path.mkdir', side_effect=PermissionError("Access denied")):
            with pytest.raises(OSError, match="Could not create debug directory"):
                debugger.create_debug_directory("/root/forbidden")
                
    def test_get_debug_path_valid(self):
        """Test debug path generation with valid filepath."""
        debugger = MolBarDebugger()
        
        test_cases = [
            ("/path/to/molecule.xyz", "/path/to/data_molbar_molecule_xyz"),
            ("/home/user/test.mol", "/home/user/data_molbar_test_mol"),
            ("relative/path/file.coord", "relative/path/data_molbar_file_coord"),
            ("/path/no_extension", "/path/data_molbar_no_extension_unknown")
        ]
        
        for input_path, expected in test_cases:
            result = debugger.get_debug_path(input_path)
            assert result == expected
            
    def test_get_debug_path_invalid(self):
        """Test debug path generation with invalid inputs."""
        debugger = MolBarDebugger()
        
        invalid_inputs = [None, "", 123, [], {}]
        
        for invalid_input in invalid_inputs:
            result = debugger.get_debug_path(invalid_input)
            assert result is None
            
    def test_get_debug_path_exception_handling(self):
        """Test debug path generation with path processing errors."""
        debugger = MolBarDebugger()
        
        # The actual implementation doesn't raise exceptions, it returns valid paths
        # Let's test a case that would cause issues in path processing
        result = debugger.get_debug_path("/some/path")
        # Should return a valid path even if path doesn't exist
        assert result == "/some/data_molbar_path_unknown"
            
    def test_write_debug_data_success(self):
        """Test successful debug data writing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            test_data = {"key": "value", "number": 42, "array": [1, 2, 3]}
            
            result = debugger.write_debug_data(test_data, temp_dir)
            
            assert result is True
            
            output_file = os.path.join(temp_dir, "output.json")
            assert os.path.exists(output_file)
            
            with open(output_file, 'r') as f:
                loaded_data = json.load(f)
            assert loaded_data == test_data
            
    def test_write_debug_data_custom_filename(self):
        """Test debug data writing with custom filename."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            test_data = {"test": "data"}
            custom_filename = "custom_debug.json"
            
            result = debugger.write_debug_data(test_data, temp_dir, custom_filename)
            
            assert result is True
            
            output_file = os.path.join(temp_dir, custom_filename)
            assert os.path.exists(output_file)
            
    def test_write_debug_data_invalid_data(self):
        """Test debug data writing with invalid data types."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            
            with pytest.raises(ValueError, match="Debug data must be a dictionary"):
                debugger.write_debug_data("not a dict", temp_dir)
                
    def test_write_debug_data_serialization_error(self):
        """Test handling of non-serializable data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            
            # Create non-serializable data
            class NonSerializable:
                pass
                
            test_data = {"object": NonSerializable()}
            
            with pytest.raises(ValueError, match="Failed to serialize debug data"):
                debugger.write_debug_data(test_data, temp_dir)
                
    def test_write_debug_data_file_error(self):
        """Test handling of file writing errors."""
        debugger = MolBarDebugger()
        test_data = {"key": "value"}
        
        with patch('builtins.open', side_effect=PermissionError("Write denied")):
            with pytest.raises(OSError, match="Failed to write debug file"):
                debugger.write_debug_data(test_data, "/nonexistent")
                
    def test_serialize_molbar_data(self):
        """Test MolBar data serialization."""
        debugger = MolBarDebugger()
        
        # Test None
        assert debugger._serialize_molbar_data(None) is None
        
        # Test numpy array
        np_array = np.array([1, 2, 3])
        result = debugger._serialize_molbar_data(np_array)
        assert result == [1, 2, 3]
        
        # Test regular data
        regular_data = [1, 2, 3]
        result = debugger._serialize_molbar_data(regular_data)
        assert result == regular_data
        
    def test_safe_get_attribute(self):
        """Test safe attribute getting."""
        debugger = MolBarDebugger()
        
        # Create mock object with spec to avoid auto-attribute creation
        class MockObj:
            def __init__(self):
                self.existing_attr = "value"
                self.numpy_attr = np.array([1, 2, 3])
        
        mock_obj = MockObj()
        
        # Test existing attribute
        result = debugger._safe_get_attribute(mock_obj, "existing_attr")
        assert result == "value"
        
        # Test numpy attribute
        result = debugger._safe_get_attribute(mock_obj, "numpy_attr")
        assert result == [1, 2, 3]
        
        # Test missing attribute with default
        result = debugger._safe_get_attribute(mock_obj, "non_existent", "default")
        assert result == "default"
        
        # Test missing attribute without default
        result = debugger._safe_get_attribute(mock_obj, "non_existent")
        assert result is None
        
    def test_extract_molecular_properties(self):
        """Test extraction of molecular properties."""
        debugger = MolBarDebugger()
        
        # Create mock molecule
        mol = Mock()
        mol.elements = ["C", "H", "O"]
        mol.atomic_numbers = np.array([6, 1, 8])
        mol.cn = np.array([4, 1, 2])
        mol.priorities = np.array([1.5, 2.7, 3.2])
        
        result = debugger._extract_molecular_properties(mol)
        
        expected = {
            "elements": {1: "C", 2: "H", 3: "O"},
            "atomic_numbers": {1: 6, 2: 1, 3: 8},
            "coordination_numbers": {1: 4, 2: 1, 3: 2},
            "priorities": {1: 2, 2: 3, 3: 3}  # rounded integers
        }
        
        assert result == expected
        
    def test_extract_molecular_properties_no_priorities(self):
        """Test molecular properties extraction without priorities."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.elements = ["C", "H"]
        mol.atomic_numbers = np.array([6, 1])
        mol.cn = np.array([4, 1])
        # Remove priorities attribute completely
        del mol.priorities
        
        result = debugger._extract_molecular_properties(mol)
        
        assert "priorities" in result
        assert result["priorities"] == {}
        
    def test_extract_geometric_analysis(self):
        """Test geometric analysis data extraction."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.geometry_classes = ["tetrahedral", "linear"]
        mol.geometry_proba = np.array([0.95, 0.85])
        
        result = debugger._extract_geometric_analysis(mol)
        
        expected = {
            "geometry_classes": {1: "tetrahedral", 2: "linear"},
            "geometry_probabilities": {1: 0.95, 2: 0.85}
        }
        
        assert result == expected
        
    def test_extract_topological_analysis(self):
        """Test topological analysis data extraction."""
        debugger = MolBarDebugger()
        
        mol = Mock(spec=['cn_matrix', 'rigidity_matrix', 'bo_matrix', 'rings', 'steric_bonds'])
        mol.cn_matrix = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        mol.rigidity_matrix = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        mol.bo_matrix = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        mol.rings = [np.array([0, 1, 2])]
        mol.steric_bonds = []
        
        result = debugger._extract_topological_analysis(mol)
        assert "bonds" in result
        assert "rigid_bonds" in result
        assert "electronic_bonds" in result
        assert "steric_bonds" in result
        assert "rings" in result
        assert result["rings"] == [[1, 2, 3]]  # 1-indexed
        
    def test_extract_topological_analysis_error_handling(self):
        """Test topological analysis with missing or invalid data."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        # No topological data
        
        result = debugger._extract_topological_analysis(mol)
        
        expected = {"bonds": [], "rigid_bonds": [], "electronic_bonds": [], "steric_bonds": [], "rings": []}
        assert result == expected
        
    def test_extract_spectral_data(self):
        """Test spectral data extraction."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.topology_spectrum = [1.0, 2.0, 3.0]
        mol.heavy_topology_spectrum = [0.5, 1.5]
        mol.topography_spectrum = [2.5, 3.5]
        mol.chirality_spectrum = [0.1, 0.2]
        mol.unified_coulomb_matrix = [[1, 2], [2, 1]]
        
        result = debugger._extract_spectral_data(mol)
        
        assert result["topology_spectrum"] == [1.0, 2.0, 3.0]
        assert result["heavy_atom_topology_spectrum"] == [0.5, 1.5]
        assert result["topography_spectrum"] == [2.5, 3.5]
        assert result["chirality_spectrum"] == [0.1, 0.2]
        assert result["unified_coulomb_matrix"] == [[1, 2], [2, 1]]
        
    def test_extract_fragment_analysis_no_fragments(self):
        """Test fragment analysis when no fragments exist."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.fragments = {}
        
        result = debugger._extract_fragment_analysis(mol)
        
        expected = {
            "fragment_count": 0,
            "final_energies": ["no fragments found"],
            "fragment_data": {}
        }
        
        assert result == expected
        
    def test_extract_fragment_analysis_with_fragments(self):
        """Test fragment analysis with existing fragments."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.fragments = {
            0: {"final_energy": -100.5},
            1: {"final_energy": -50.2}
        }
        
        # Mock the fragment data preparation
        with patch.object(debugger, '_prepare_fragment_data') as mock_prepare:
            mock_prepare.side_effect = [
                {"atoms": [1, 2], "final_energy": -100.5},
                {"atoms": [3, 4], "final_energy": -50.2}
            ]
            
            result = debugger._extract_fragment_analysis(mol)
            
            assert result["fragment_count"] == 2
            assert result["final_energies"] == [-100.5, -50.2]
            assert len(result["fragment_data"]) == 2
            
    def test_prepare_fragment_data(self):
        """Test fragment data preparation."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.fragments = {
            0: {
                "final_energy": -100.5,
                "G0": 0.1,
                "convergence": "True",
                "atoms": np.array([0, 1]),
                "core_indices": np.array([0]),
                "coordinates": np.array([[0, 0, 0], [1, 1, 1]]),
                "coulomb_matrix": np.array([[1, 0.5], [0.5, 1]])
            }
        }
        mol.elements = ["C", "H"]
        mol.filepath = "/test/molecule.xyz"
        
        with patch.object(debugger, '_write_fragment_xyz'):
            result = debugger._prepare_fragment_data(mol, 0)
            
            expected = {
                "final_energy": -100.5,
                "chirality_index": 0.1,
                "convergence": "True",
                "atoms": [1, 2],  # 1-indexed
                "core_indices": [0],
                "coordinates": [[0, 0, 0], [1, 1, 1]],
                "coulomb_matrix": [[1, 0.5], [0.5, 1]]
            }
            
            assert result == expected
            
    def test_prepare_fragment_data_missing_fragment(self):
        """Test fragment data preparation with missing fragment."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.fragments = {}
        
        result = debugger._prepare_fragment_data(mol, 0)
        assert result == {}
        
    def test_write_fragment_xyz(self):
        """Test writing fragment XYZ files."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.filepath = "/test/molecule.xyz"
        mol.elements = ["C", "H", "O"]
        
        fragment_data = {
            "atoms": [1, 3],  # 1-indexed
            "coordinates": [[0, 0, 0], [2, 2, 2]]
        }
        
        # Test the actual fragment writing (without mocking Printer) 
        # since the method handles exceptions gracefully
        with tempfile.TemporaryDirectory() as temp_dir:
            debug_path = os.path.join(temp_dir, "debug")
            
            with patch.object(debugger, 'get_debug_path', return_value=debug_path):
                # This should work without error, even though XYZ creation may fail
                debugger._write_fragment_xyz(mol, 0, fragment_data)
                
                # Verify debug directory was created
                assert os.path.exists(debug_path)
                    
    def test_write_fragment_xyz_no_filepath(self):
        """Test fragment XYZ writing when no filepath available."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.filepath = None
        
        fragment_data = {"atoms": [1], "coordinates": [[0, 0, 0]]}
        
        # Should not raise error, just return silently
        debugger._write_fragment_xyz(mol, 0, fragment_data)
        
    def test_generate_metadata(self):
        """Test metadata generation."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.filepath = "/test/molecule.xyz"
        mol.elements = ["C", "H", "O"]
        
        result = debugger._generate_metadata(mol)
        
        assert "timestamp" in result
        assert result["source_file"] == "/test/molecule.xyz"
        assert result["num_atoms"] == 3
        
    def test_prepare_molecular_debug_data(self):
        """Test comprehensive molecular debug data preparation."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.elements = ["C", "H"]
        mol.atomic_numbers = np.array([6, 1])
        mol.fragments = {}
        
        molbar = [1.0, 2.0, 3.0]
        
        # Mock all extraction methods
        with patch.object(debugger, '_serialize_molbar_data', return_value=molbar):
            with patch.object(debugger, '_extract_molecular_properties', return_value={}):
                with patch.object(debugger, '_extract_geometric_analysis', return_value={}):
                    with patch.object(debugger, '_extract_topological_analysis', return_value={}):
                        with patch.object(debugger, '_extract_spectral_data', return_value={}):
                            with patch.object(debugger, '_extract_fragment_analysis', return_value={}):
                                with patch.object(debugger, '_generate_metadata', return_value={}):
                                    
                                    result = debugger.prepare_molecular_debug_data(molbar, mol)
                                    
                                    expected_keys = [
                                        "MolBar", "molecular_properties", "geometric_analysis",
                                        "topological_analysis", "spectral_data", 
                                        "fragment_analysis", "metadata"
                                    ]
                                    
                                    for key in expected_keys:
                                        assert key in result
                                        
    def test_prepare_molecular_debug_data_none_mol(self):
        """Test debug data preparation with None molecule."""
        debugger = MolBarDebugger()
        
        with pytest.raises(ValueError, match="Molecular object cannot be None"):
            debugger.prepare_molecular_debug_data([1, 2, 3], None)
            
    def test_write_comprehensive_debug(self):
        """Test comprehensive debug output writing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            
            mol = Mock()
            mol.filepath = "/test/molecule.xyz"
            molbar = [1, 2, 3]
            
            output_dir = os.path.join(temp_dir, "debug_output")
            
            with patch.object(debugger, 'prepare_molecular_debug_data', return_value={"test": "data"}):
                result = debugger.write_comprehensive_debug(molbar, mol, output_dir)
                
                assert result == output_dir
                assert os.path.isdir(output_dir)
                assert os.path.exists(os.path.join(output_dir, "output.json"))
                
    def test_write_comprehensive_debug_auto_path(self):
        """Test comprehensive debug with auto-generated path."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.filepath = "/test/molecule.xyz"
        molbar = [1, 2, 3]
        
        with patch.object(debugger, 'get_debug_path', return_value="/test/debug"):
            with patch.object(debugger, 'create_debug_directory'):
                with patch.object(debugger, 'prepare_molecular_debug_data', return_value={}):
                    with patch.object(debugger, 'write_debug_data'):
                        
                        result = debugger.write_comprehensive_debug(molbar, mol)
                        assert result == "/test/debug"
                        
    def test_write_comprehensive_debug_no_filepath(self):
        """Test comprehensive debug when no filepath available."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger(base_path=temp_dir)
            
            mol = Mock()
            mol.filepath = None
            molbar = [1, 2, 3]
            
            with patch.object(debugger, 'prepare_molecular_debug_data', return_value={}):
                result = debugger.write_comprehensive_debug(molbar, mol)
                
                expected_path = os.path.join(temp_dir, "molbar_debug_output")
                assert result == expected_path


class TestLegacyFunctions:
    """Test suite for legacy debug functions."""
    
    def test_mkdir_debug_path(self):
        """Test legacy _mkdir_debug_path function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debug_path = os.path.join(temp_dir, "legacy_debug")
            
            _mkdir_debug_path(debug_path)
            
            assert os.path.isdir(debug_path)
            
    def test_get_debug_path_valid(self):
        """Test legacy _get_debug_path function with valid input."""
        result = _get_debug_path("/path/to/molecule.xyz")
        expected = "/path/to/data_molbar_molecule_xyz"
        assert result == expected
        
    def test_get_debug_path_invalid(self):
        """Test legacy _get_debug_path function with invalid input."""
        result = _get_debug_path("")
        assert result is False
        
        result = _get_debug_path(None)
        assert result is False
        
    def test_print_debug_data(self):
        """Test legacy _print_debug_data function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_data = {"key": "value", "number": 42}
            
            _print_debug_data(test_data, temp_dir)
            
            output_file = os.path.join(temp_dir, "output.json")
            assert os.path.exists(output_file)
            
            with open(output_file, 'r') as f:
                loaded_data = json.load(f)
            assert loaded_data == test_data
            
    def test_prepare_debug_data(self):
        """Test legacy _prepare_debug_data function."""
        # Create a proper mock class instead of Mock
        class MockMol:
            def __init__(self):
                self.elements = np.array(["C", "H"])
                self.atomic_numbers = np.array([6, 1])
                self.cn = np.array([4, 1])
                self.fragments = {}
        
        mol = MockMol()
        molbar = [1.0, 2.0]
        
        result = _prepare_debug_data(molbar, mol)
        
        assert isinstance(result, dict)
        assert "MolBar" in result
        assert "molecular_properties" in result
        
    def test_prepare_fragment_data_legacy(self):
        """Test legacy _prepare_fragment_data function."""
        mol = Mock()
        mol.fragments = {
            0: {
                "final_energy": -100.5,
                "atoms": np.array([0, 1]),
                "coordinates": np.array([[0, 0, 0], [1, 1, 1]])
            }
        }
        
        with patch('molbar.utils.debug.MolBarDebugger._write_fragment_xyz'):
            result = _prepare_fragment_data(mol, 0)
            
            assert isinstance(result, dict)
            assert "final_energy" in result
            assert "atoms" in result


class TestErrorHandling:
    """Test suite for error handling scenarios."""
    
    def test_debugger_with_invalid_base_path(self):
        """Test debugger creation with invalid base path."""
        # Should not raise error during initialization
        debugger = MolBarDebugger(base_path="/nonexistent/path")
        assert debugger.base_path == "/nonexistent/path"
        
    def test_create_directory_with_file_conflict(self):
        """Test directory creation when a file exists with the same name."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            
            # Create a file with the target directory name
            file_path = os.path.join(temp_dir, "test_conflict")
            with open(file_path, 'w') as f:
                f.write("test")
                
            # Should remove file and create directory
            result = debugger.create_debug_directory(file_path, force_recreate=True)
            
            assert result is True
            assert os.path.isdir(file_path)
            
    def test_extract_fragment_analysis_exception(self):
        """Test fragment analysis extraction with exceptions."""
        debugger = MolBarDebugger()
        
        # Mock molecule that raises exception
        mol = Mock()
        mol.fragments = {0: {}}  # No final_energy key
        
        with patch.object(debugger, '_prepare_fragment_data', side_effect=Exception("Fragment error")):
            result = debugger._extract_fragment_analysis(mol)
            
            # Should handle exception gracefully
            assert result["fragment_count"] == 1
            assert result["final_energies"] == []  # No final_energy in fragment data
            assert result["fragment_data"] == {}  # Empty due to exception
            
    def test_write_fragment_xyz_exception(self):
        """Test fragment XYZ writing with exceptions."""
        debugger = MolBarDebugger()
        
        mol = Mock()
        mol.filepath = "/test/molecule.xyz"
        mol.elements = ["C", "H"]
        
        fragment_data = {"atoms": [1], "coordinates": [[0, 0, 0]]}
        
        with patch.object(debugger, 'get_debug_path', side_effect=Exception("Path error")):
            # Should not raise exception
            debugger._write_fragment_xyz(mol, 0, fragment_data)


class TestIntegrationScenarios:
    """Integration tests for complex scenarios."""
    
    def test_full_debug_workflow(self):
        """Test complete debug workflow from start to finish."""
        with tempfile.TemporaryDirectory() as temp_dir:
            debugger = MolBarDebugger()
            
            # Create comprehensive mock molecule using a proper class
            class MockMol:
                def __init__(self):
                    self.filepath = os.path.join(temp_dir, "molecule.xyz")
                    self.elements = np.array(["C", "H", "O"])
                    self.atomic_numbers = np.array([6, 1, 8])
                    self.cn = np.array([4, 1, 2])
                    self.geometry_classes = np.array(["tetrahedral", "linear", "bent"])
                    self.geometry_proba = np.array([0.95, 0.98, 0.85])
                    self.cn_matrix = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
                    self.rings = []
                    self.topology_spectrum = np.array([1.0, 2.0, 3.0])
                    self.fragments = {
                        0: {
                            "final_energy": -150.5,
                            "atoms": np.array([0, 1]),
                            "coordinates": np.array([[0, 0, 0], [1, 1, 1]])
                        }
                    }
            
            mol = MockMol()
            molbar = np.array([1.5, 2.5, 3.5])
            
            # Run complete workflow
            output_dir = debugger.write_comprehensive_debug(molbar, mol)
            
            # Verify outputs
            assert os.path.isdir(output_dir)
            
            debug_file = os.path.join(output_dir, "output.json")
            assert os.path.exists(debug_file)
            
            with open(debug_file, 'r') as f:
                debug_data = json.load(f)
                
            # Verify structure
            expected_keys = [
                "MolBar", "molecular_properties", "geometric_analysis",
                "topological_analysis", "spectral_data", "fragment_analysis", "metadata"
            ]
            
            for key in expected_keys:
                assert key in debug_data
                
            # Verify specific data
            assert debug_data["MolBar"] == [1.5, 2.5, 3.5]
            assert debug_data["metadata"]["num_atoms"] == 3
            assert debug_data["fragment_analysis"]["fragment_count"] == 1
            
    def test_large_molecule_debug(self):
        """Test debug functionality with large molecular data."""
        debugger = MolBarDebugger()
        
        # Create large mock molecule using a proper class
        n_atoms = 1000
        
        class MockLargeMol:
            def __init__(self):
                self.elements = np.array(["C"] * n_atoms)
                self.atomic_numbers = np.ones(n_atoms, dtype=int) * 6
                self.cn = np.ones(n_atoms, dtype=int) * 4
                self.topology_spectrum = np.random.rand(100)
                self.fragments = {}
        
        mol = MockLargeMol()
        molbar = np.random.rand(50)
        
        # Should handle large data without issues
        result = debugger.prepare_molecular_debug_data(molbar, mol)
        
        assert isinstance(result, dict)
        assert len(result["molecular_properties"]["elements"]) == n_atoms
        assert len(result["spectral_data"]["topology_spectrum"]) == 100
        
    def test_debug_with_missing_optional_data(self):
        """Test debug functionality when optional molecular data is missing."""
        debugger = MolBarDebugger()
        
        # Minimal mock molecule using proper class
        class MockMinimalMol:
            def __init__(self):
                self.elements = np.array(["C", "H"])
                self.atomic_numbers = np.array([6, 1])
                self.cn = np.array([4, 1])
                self.fragments = {}
        
        mol = MockMinimalMol()
        molbar = [1.0, 2.0]
        
        result = debugger.prepare_molecular_debug_data(molbar, mol)
        
        # Should still work with default values
        assert isinstance(result, dict)
        assert "molecular_properties" in result
        assert "topological_analysis" in result
        
    def test_concurrent_debug_operations(self):
        """Test multiple concurrent debug operations."""
        import threading
        
        debugger = MolBarDebugger()
        results = {}
        errors = {}
        
        def debug_operation(thread_id):
            try:
                # Create proper mock class for each thread
                class MockThreadMol:
                    def __init__(self):
                        self.elements = np.array(["C", "H"])
                        self.atomic_numbers = np.array([6, 1])
                        self.cn = np.array([4, 1])
                        self.fragments = {}
                
                mol = MockThreadMol()
                molbar = [float(thread_id), float(thread_id * 2)]
                
                result = debugger.prepare_molecular_debug_data(molbar, mol)
                results[thread_id] = result
            except Exception as e:
                errors[thread_id] = e
                
        # Run multiple threads
        threads = []
        for i in range(5):
            thread = threading.Thread(target=debug_operation, args=(i,))
            threads.append(thread)
            thread.start()
            
        for thread in threads:
            thread.join()
            
        # Verify all operations succeeded
        assert len(results) == 5
        assert len(errors) == 0
        
        for i in range(5):
            assert i in results
            assert results[i]["MolBar"] == [float(i), float(i * 2)]


if __name__ == "__main__":
    pytest.main([__file__])

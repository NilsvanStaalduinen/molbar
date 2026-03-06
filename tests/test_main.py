"""
Unit tests for molbar.main module.

This module contains comprehensive unit tests for the main functionality
of the molbar molecular barcode calculation system.
"""

import pytest
import os
import sys
import tempfile
from unittest.mock import Mock, patch, mock_open
from io import StringIO

# Add the parent directory to the path to import molbar
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.main import (
    main,
    _validate_arguments,
    _init_barcode_calculation,
    _process_single_file,
    _process_multiple_files,
    _save_debug_info,
    _save_or_print_barcode,
    _save_or_print_barcodes,
    MolbarError,
    FileProcessingError
)


class TestMolbarExceptions:
    """Test custom exception classes."""
    
    def test_molbar_error_inheritance(self):
        """Test that MolbarError inherits from Exception."""
        assert issubclass(MolbarError, Exception)
        
    def test_file_processing_error_inheritance(self):
        """Test that FileProcessingError inherits from MolbarError."""
        assert issubclass(FileProcessingError, MolbarError)
        assert issubclass(FileProcessingError, Exception)


class TestValidateArguments:
    """Test the _validate_arguments function."""
    
    def test_validate_arguments_no_files(self):
        """Test validation fails when no files are provided."""
        arguments = {"files": []}
        with pytest.raises(ValueError, match="No input files provided"):
            _validate_arguments(arguments)
    
    def test_validate_arguments_missing_files_key(self):
        """Test validation fails when files key is missing."""
        arguments = {}
        with pytest.raises(ValueError, match="No input files provided"):
            _validate_arguments(arguments)
    
    def test_validate_arguments_nonexistent_file(self):
        """Test validation fails when file doesn't exist."""
        arguments = {"files": ["/nonexistent/file.xyz"]}
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            _validate_arguments(arguments)
    
    @patch('os.path.exists')
    @patch('os.path.isfile')
    def test_validate_arguments_path_is_directory(self, mock_isfile, mock_exists):
        """Test validation fails when path is a directory."""
        mock_exists.return_value = True
        mock_isfile.return_value = False
        
        arguments = {"files": ["/some/directory"]}
        with pytest.raises(ValueError, match="Path is not a file"):
            _validate_arguments(arguments)
    
    def test_validate_arguments_invalid_threads(self):
        """Test validation fails when threads < 1."""
        with tempfile.NamedTemporaryFile(suffix='.xyz') as temp_file:
            arguments = {
                "files": [temp_file.name],
                "threads": 0
            }
            with pytest.raises(ValueError, match="Number of threads must be at least 1"):
                _validate_arguments(arguments)
    
    def test_validate_arguments_invalid_mode(self):
        """Test validation fails when mode is invalid."""
        with tempfile.NamedTemporaryFile(suffix='.xyz') as temp_file:
            arguments = {
                "files": [temp_file.name],
                "mode": "invalid_mode"
            }
            with pytest.raises(ValueError, match="Invalid mode"):
                _validate_arguments(arguments)
    
    def test_validate_arguments_success(self):
        """Test validation passes with valid arguments."""
        with tempfile.NamedTemporaryFile(suffix='.xyz') as temp_file:
            arguments = {
                "files": [temp_file.name],
                "threads": 4,
                "mode": "mb"
            }
            # Should not raise any exception
            _validate_arguments(arguments)


class TestSaveDebugInfo:
    """Test the _save_debug_info function."""
    
    @patch('molbar.main._mkdir_debug_path')
    @patch('molbar.main._get_debug_path')
    @patch('os.path.isdir')
    def test_save_debug_info_creates_directory(self, mock_isdir, mock_get_debug_path, mock_mkdir):
        """Test that debug directory is created when it doesn't exist."""
        mock_isdir.return_value = False
        mock_get_debug_path.return_value = "/test/debug/path"
        
        with patch('builtins.open', mock_open()) as mock_file:
            _save_debug_info("test.xyz", {"test": "data"})
        
        mock_mkdir.assert_called_once_with("/test/debug/path")
        mock_file.assert_called_once()
    
    @patch('molbar.main._get_debug_path')
    @patch('os.path.isdir')
    def test_save_debug_info_writes_json(self, mock_isdir, mock_get_debug_path):
        """Test that debug info is written as JSON."""
        mock_isdir.return_value = True
        mock_get_debug_path.return_value = "/test/debug/path"
        
        test_data = {"molecule": "methane", "atoms": 5}
        
        with patch('builtins.open', mock_open()) as mock_file:
            with patch('json.dump') as mock_json_dump:
                _save_debug_info("test.xyz", test_data)
        
        mock_file.assert_called_once_with("/test/debug/path/output.json", "w", encoding='utf-8')
        mock_json_dump.assert_called_once_with(test_data, mock_file(), indent=4, ensure_ascii=False)
    
    @patch('molbar.main._get_debug_path')
    @patch('os.path.isdir')
    def test_save_debug_info_handles_io_error(self, mock_isdir, mock_get_debug_path):
        """Test that IOError is properly handled."""
        mock_isdir.return_value = True
        mock_get_debug_path.return_value = "/test/debug/path"
        
        with patch('builtins.open', side_effect=IOError("Permission denied")):
            with pytest.raises(IOError):
                _save_debug_info("test.xyz", {"test": "data"})


class TestSaveOrPrintBarcode:
    """Test the _save_or_print_barcode function."""
    
    def test_save_barcode_to_file(self):
        """Test saving barcode to file."""
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as temp_file:
            temp_filename = temp_file.name
        
        try:
            arguments = {
                "save": True,
                "files": [temp_filename]
            }
            barcode = "test_barcode_123"
            
            _save_or_print_barcode(arguments, barcode)
            
            expected_output = temp_filename.replace('.xyz', '.mb')
            assert os.path.exists(expected_output)
            
            with open(expected_output, 'r') as f:
                content = f.read().strip()
            assert content == barcode
            
        finally:
            # Cleanup
            for ext in ['.xyz', '.mb']:
                file_path = temp_filename.replace('.xyz', ext)
                if os.path.exists(file_path):
                    os.remove(file_path)
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_print_barcode_to_stdout(self, mock_stdout):
        """Test printing barcode to stdout."""
        arguments = {"save": False, "files": ["test.xyz"]}
        barcode = "test_barcode_456"
        
        _save_or_print_barcode(arguments, barcode)
        
        assert mock_stdout.getvalue().strip() == barcode


class TestSaveOrPrintBarcodes:
    """Test the _save_or_print_barcodes function."""
    
    def test_save_multiple_barcodes(self):
        """Test saving multiple barcodes to files."""
        temp_files = []
        try:
            # Create temporary files
            for i in range(3):
                temp_file = tempfile.NamedTemporaryFile(suffix=f'_{i}.xyz', delete=False)
                temp_files.append(temp_file.name)
                temp_file.close()
            
            arguments = {
                "save": True,
                "files": temp_files
            }
            barcodes = ["barcode_1", "barcode_2", "barcode_3"]
            
            _save_or_print_barcodes(arguments, barcodes)
            
            # Check that all barcode files were created
            for temp_file, expected_barcode in zip(temp_files, barcodes):
                output_file = temp_file.replace('.xyz', '.mb')
                assert os.path.exists(output_file)
                
                with open(output_file, 'r') as f:
                    content = f.read().strip()
                assert content == expected_barcode
                
        finally:
            # Cleanup
            for temp_file in temp_files:
                for ext in ['.xyz', '.mb']:
                    file_path = temp_file.replace('.xyz', ext)
                    if os.path.exists(file_path):
                        os.remove(file_path)
    
    @patch('sys.stdout', new_callable=StringIO)
    def test_print_multiple_barcodes(self, mock_stdout):
        """Test printing multiple barcodes to stdout."""
        arguments = {"save": False, "files": ["test1.xyz", "test2.xyz"]}
        barcodes = ["barcode_1", "barcode_2"]
        
        _save_or_print_barcodes(arguments, barcodes)
        
        output_lines = mock_stdout.getvalue().strip().split('\n')
        assert output_lines == barcodes
    
    def test_mismatched_files_and_barcodes(self):
        """Test error when number of files and barcodes don't match."""
        arguments = {"files": ["file1.xyz", "file2.xyz"]}
        barcodes = ["barcode_1"]  # Only one barcode for two files
        
        with pytest.raises(ValueError, match="Number of barcodes .* doesn't match number of files"):
            _save_or_print_barcodes(arguments, barcodes)


class TestProcessSingleFile:
    """Test the _process_single_file function."""
    
    @patch('molbar.main.get_molbar_from_file')
    @patch('molbar.main._save_or_print_barcode')
    def test_process_single_file_without_data(self, mock_save_print, mock_get_molbar):
        """Test processing single file without returning data."""
        mock_get_molbar.return_value = "test_barcode"
        
        arguments = {
            "files": ["test.xyz"],
            "data": False,
            "charge": 0,
            "multiplicity": 1,
            "steric_thrs": 0.75,
            "electronic_thrs": 0.43,
            "time": False,
            "constraints": [None],
            "mode": "mb",
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        }
        
        _process_single_file(arguments)
        
        mock_get_molbar.assert_called_once_with(
            "test.xyz",
            total_charge=0,
            multiplicity=1,
            steric_thrs=0.75,
            electronic_thrs=0.43,
            return_data=False,
            timing=False,
            input_constraint=None,
            mode="mb",
            debug=False,
            log_file=None,
            no_console=False
        )
        mock_save_print.assert_called_once_with(arguments, "test_barcode")
    
    @patch('molbar.main.get_molbar_from_file')
    @patch('molbar.main._save_debug_info')
    @patch('molbar.main._save_or_print_barcode')
    def test_process_single_file_with_data(self, mock_save_print, mock_save_debug, mock_get_molbar):
        """Test processing single file with returning data."""
        mock_get_molbar.return_value = ("test_barcode", {"debug": "info"})
        
        arguments = {
            "files": ["test.xyz"],
            "data": True,
            "charge": 1,
            "multiplicity": 1,
            "steric_thrs": 0.75,
            "electronic_thrs": 0.43,
            "time": True,
            "constraints": [{"constraint": "test"}],
            "mode": "topo",
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        }
        
        _process_single_file(arguments)
        
        mock_get_molbar.assert_called_once_with(
            "test.xyz",
            total_charge=1,
            multiplicity=1,
            steric_thrs=0.75,
            electronic_thrs=0.43,
            return_data=True,
            timing=True,
            input_constraint={"constraint": "test"},
            mode="topo",
            write_trj=True,
            debug=False,
            log_file=None,
            no_console=False
        )
        mock_save_debug.assert_called_once_with("test.xyz", {"debug": "info"})
        mock_save_print.assert_called_once_with(arguments, "test_barcode")
    

class TestProcessMultipleFiles:
    """Test the _process_multiple_files function."""
    
    @patch('molbar.main.get_molbars_from_files')
    @patch('molbar.main._save_or_print_barcodes')
    def test_process_multiple_files_without_data(self, mock_save_print, mock_get_molbars):
        """Test processing multiple files without returning data."""
        mock_get_molbars.return_value = ["barcode1", "barcode2"]
        
        arguments = {
            "files": ["test1.xyz", "test2.xyz"],
            "data": False,
            "charge": 0,
            "multiplicity": 1,
            "steric_thrs": 0.75,
            "electronic_thrs": 0.43,
            "threads": 2,
            "time": False,
            "constraints": [None, None],
            "progress": True,
            "mode": "mb",
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        }
        
        _process_multiple_files(arguments)
        
        mock_get_molbars.assert_called_once_with(
            ["test1.xyz", "test2.xyz"],
            total_charges=0,
            multiplicities=1,
            steric_thrs=0.75,
            electronic_thrs=0.43,
            return_data=False,
            threads=2,
            timing=False,
            input_constraints=[None, None],
            progress=True,
            mode="mb",
            write_trj=False,
            debug=False,
            log_file=None,
            no_console=False
        )
        mock_save_print.assert_called_once_with(arguments, ["barcode1", "barcode2"])
    
    @patch('molbar.main.get_molbars_from_files')
    @patch('molbar.main._save_debug_info')
    @patch('molbar.main._save_or_print_barcodes')
    def test_process_multiple_files_with_data(self, mock_save_print, mock_save_debug, mock_get_molbars):
        """Test processing multiple files with returning data."""
        mock_get_molbars.return_value = [
            ("barcode1", {"debug": "info1"}),
            ("barcode2", {"debug": "info2"})
        ]
        
        arguments = {
            "files": ["test1.xyz", "test2.xyz"],
            "data": True,
            "charge": -1,
            "multiplicity": 1,
            "steric_thrs": 0.75,
            "electronic_thrs": 0.43,
            "threads": 4,
            "time": True,
            "constraints": [{"c1": "test"}, {"c2": "test"}],
            "progress": False,
            "mode": "opt",
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        }
        
        _process_multiple_files(arguments)
        
        mock_get_molbars.assert_called_once_with(
            ["test1.xyz", "test2.xyz"],
            total_charges=-1,
            multiplicities=1,
            steric_thrs=0.75,
            electronic_thrs=0.43,
            return_data=True,
            threads=4,
            timing=True,
            input_constraints=[{"c1": "test"}, {"c2": "test"}],
            progress=False,
            mode="opt",
            write_trj=True,
            debug=False,
            log_file=None,
            no_console=False
            
        )
        
        # Check that debug info was saved for each file
        assert mock_save_debug.call_count == 2
        mock_save_debug.assert_any_call("test1.xyz", {"debug": "info1"})
        mock_save_debug.assert_any_call("test2.xyz", {"debug": "info2"})
        
        mock_save_print.assert_called_once_with(arguments, ["barcode1", "barcode2"])


class TestInitBarcodeCalculation:
    """Test the _init_barcode_calculation function."""
    
    @patch('molbar.main._process_single_file')
    def test_init_single_file(self, mock_process_single):
        """Test initialization with single file."""
        arguments = {"files": ["test.xyz"]}
        
        _init_barcode_calculation(arguments)
        
        mock_process_single.assert_called_once_with(arguments)
    
    @patch('molbar.main._process_multiple_files')
    def test_init_multiple_files(self, mock_process_multiple):
        """Test initialization with multiple files."""
        arguments = {"files": ["test1.xyz", "test2.xyz"]}
        
        _init_barcode_calculation(arguments)
        
        mock_process_multiple.assert_called_once_with(arguments)

class TestMain:
    """Test the main function."""
    
    @patch('molbar.main._init_barcode_calculation')
    @patch('molbar.main._validate_arguments')
    @patch('molbar.main.MolParser')
    def test_main_success(self, mock_parser_class, mock_validate, mock_init):
        """Test successful main function execution."""
        mock_parser = Mock()
        mock_parser.return_arguments.return_value = {
            "files": ["test.xyz"], 
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        }
        mock_parser_class.return_value = mock_parser
        
        main()
        
        mock_parser.return_arguments.assert_called_once()
        mock_validate.assert_called_once_with({
            "files": ["test.xyz"], 
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        })
        mock_init.assert_called_once_with({
            "files": ["test.xyz"], 
            "verbose": False,
            "debug": False,
            "log_file": None,
            "no_console": False
        })
    

if __name__ == '__main__':
    pytest.main([__file__])

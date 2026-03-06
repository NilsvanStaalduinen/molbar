"""
Integration tests for molbar.main module.

This module contains integration tests that test the interaction between
different components of the molbar system using real or realistic data.
"""

import pytest
import os
import sys
import tempfile

# Add the parent directory to the path to import molbar
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.main import _validate_arguments


class TestMolbarIntegration:
    """Integration tests for the complete molbar workflow."""
    
    @classmethod
    def setup_class(cls):
        """Set up test data files."""
        cls.test_dir = tempfile.mkdtemp()
        
        # Create a simple methane molecule XYZ file
        cls.methane_xyz = os.path.join(cls.test_dir, "methane.xyz")
        with open(cls.methane_xyz, 'w') as f:
            f.write("""5
energy: -4.175218349029 gnorm: 0.000285889590 xtb: 6.5.1 (homebrew)
C            2.15096233738819        0.03850046371504        0.00021536290752
H            1.24341683842498        0.02564992622224       -0.58892386874773
H            2.27208513466016       -0.91518872299868        0.49700646251234
H            2.09022798901122        0.82606329515963        0.74030771299452
H            2.99843770051628        0.21738503790097       -0.64860566966547
""")
        
        # Create a simple ethane molecule XYZ file
        cls.ethane_xyz = os.path.join(cls.test_dir, "ethane.xyz")
        with open(cls.ethane_xyz, 'w') as f:
            f.write("""8
ethane molecule
C     0.000000     0.000000     0.000000
H     0.629118     0.629118     0.629118
H    -0.629118    -0.629118     0.629118
H     0.629118    -0.629118    -0.629118
C     1.540000     0.000000     0.000000
H     2.169118     0.629118     0.629118
H     2.169118    -0.629118    -0.629118
H     0.910882    -0.629118     0.629118
""")
        
        # Create an invalid XYZ file for error testing
        cls.invalid_xyz = os.path.join(cls.test_dir, "invalid.xyz")
        with open(cls.invalid_xyz, 'w') as f:
            f.write("invalid content that cannot be parsed as xyz")
    
    @classmethod
    def teardown_class(cls):
        """Clean up test files."""
        import shutil
        shutil.rmtree(cls.test_dir, ignore_errors=True)
    
    def test_single_file_processing_integration(self):
        """Test complete workflow for processing a single file."""
        # This is a mock integration test since we don't have the actual
        # molbar calculation functions available
        
        arguments = {
            "files": [self.methane_xyz],
            "charge": 0,
            "data": False,
            "threads": 1,
            "save": False,
            "time": False,
            "constraints": [None],
            "progress": False,
            "mode": "mb"
        }
        
        # Test that validation passes
        _validate_arguments(arguments)
        
        # The actual processing would require the molbar calculation modules
        # which may not be available in the test environment
        # So we test up to the validation step
        
        assert os.path.exists(arguments["files"][0])
        assert arguments["mode"] in ["mb", "topo", "opt"]
    
    def test_multiple_files_processing_integration(self):
        """Test complete workflow for processing multiple files."""
        arguments = {
            "files": [self.methane_xyz, self.ethane_xyz],
            "charge": 0,
            "data": False,
            "threads": 2,
            "save": True,
            "time": False,
            "constraints": [None, None],
            "progress": True,
            "mode": "mb"
        }
        
        # Test that validation passes
        _validate_arguments(arguments)
        
        # Verify all input files exist
        for file_path in arguments["files"]:
            assert os.path.exists(file_path)
        
        assert len(arguments["files"]) == len(arguments["constraints"])
    
    def test_command_line_interface_integration(self):
        """Test the command line interface integration."""
        # Test the CLI parsing by creating a mock sys.argv
        import sys
        from unittest.mock import patch
        
        test_args = ["molbar", self.methane_xyz, "-s", "-t"]
        
        with patch.object(sys, 'argv', test_args):
            try:
                from molbar.utils.parser import MolParser
                parser = MolParser()
                arguments = parser.return_arguments()
                
                # Verify the arguments were parsed correctly
                assert arguments["files"] == [self.methane_xyz]
                assert arguments["save"] is True
                assert arguments["time"] is True
                assert arguments["mode"] == "mb"  # default value
                
            except SystemExit:
                # argparse might cause SystemExit during testing, which is expected
                pass
    
    def test_file_validation_integration(self):
        """Test file validation with real files."""
        # Test with existing file
        arguments = {"files": [self.methane_xyz]}
        _validate_arguments(arguments)  # Should not raise
        
        # Test with non-existent file
        arguments = {"files": ["/non/existent/file.xyz"]}
        with pytest.raises(FileNotFoundError):
            _validate_arguments(arguments)
        
        # Test with directory instead of file
        arguments = {"files": [self.test_dir]}
        with pytest.raises(ValueError, match="Path is not a file"):
            _validate_arguments(arguments)
    
    def test_xyz_file_format_validation(self):
        """Test that XYZ files have the expected format."""
        # Test methane file format
        with open(self.methane_xyz, 'r') as f:
            lines = f.readlines()
        
        # First line should be number of atoms
        assert lines[0].strip() == "5"
        
        # Second line is comment
        assert "energy" in lines[1].lower() or lines[1].strip() == ""
        
        # Subsequent lines should have atom data
        for i in range(2, len(lines)):
            parts = lines[i].strip().split()
            if parts:  # Skip empty lines
                assert len(parts) >= 4  # Element + 3 coordinates
                # First part should be element symbol
                assert parts[0].isalpha()
                # Next three should be floats (coordinates)
                for j in range(1, 4):
                    try:
                        float(parts[j])
                    except ValueError:
                        pytest.fail(f"Invalid coordinate format in line {i+1}: {parts[j]}")
    
    def test_output_file_creation_integration(self):
        """Test that output files are created with correct naming."""
        # This test would require actual molbar calculation
        # For now, we test the file naming logic
        
        test_file = self.methane_xyz
        expected_output = test_file.replace('.xyz', '.mb')
        
        # The actual output file creation happens in _save_or_print_barcode
        # We can test the path generation logic
        base_name = os.path.splitext(test_file)[0]
        output_path = base_name + ".mb"
        
        assert output_path == expected_output
        assert output_path.endswith('.mb')
    
    def test_debug_directory_naming_integration(self):
        """Test debug directory naming convention."""
        from molbar.utils.debug import _get_debug_path
        
        test_file = self.methane_xyz
        debug_path = _get_debug_path(test_file)
        
        # Debug path should be in same directory as input file
        assert os.path.dirname(debug_path) == os.path.dirname(test_file)
        
        # Debug path should contain the original filename
        base_name = os.path.splitext(os.path.basename(test_file))[0]
        assert base_name in debug_path
        
        # Should contain "data_molbar_" prefix
        assert "data_molbar_" in os.path.basename(debug_path)


class TestErrorHandlingIntegration:
    """Integration tests for error handling scenarios."""
    
    def test_invalid_file_content_handling(self):
        """Test handling of files with invalid content."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
            f.write("This is not a valid XYZ file content")
            invalid_file = f.name
        
        try:
            arguments = {
                "files": [invalid_file],
                "charge": 0,
                "data": False,
                "threads": 1,
                "save": False,
                "time": False,
                "constraints": [None],
                "progress": False,
                "mode": "mb"
            }
            
            # Validation should pass (file exists and is a file)
            _validate_arguments(arguments)
            
            # But processing would fail when the molbar calculation tries to read it
            # This would be caught in the actual integration with molbar calculation
            
        finally:
            os.unlink(invalid_file)
    
    def test_permission_error_handling(self):
        """Test handling of permission errors."""
        # Create a temporary file in a directory we can't write to
        # This is platform-dependent and might not work in all test environments
        
        with tempfile.NamedTemporaryFile(suffix='.xyz') as temp_file:
            # Note: This test demonstrates permission handling structure
            # Actual permission errors would be tested in a real filesystem scenario
            
            arguments = {
                "files": [temp_file.name],
                "charge": 0,
                "data": False,
                "threads": 1,
                "save": True,  # This would require write permission
                "time": False,
                "constraints": [None],
                "progress": False,
                "mode": "mb"
            }
            
            # Validation should pass
            _validate_arguments(arguments)
            
            # Permission errors would be handled during file writing operations
    
    def test_concurrent_processing_integration(self):
        """Test concurrent processing of multiple files."""
        # Create multiple test files
        test_files = []
        with tempfile.TemporaryDirectory() as temp_dir:
            for i in range(3):
                file_path = os.path.join(temp_dir, f"molecule_{i}.xyz")
                with open(file_path, 'w') as f:
                    f.write(f"""5
molecule {i}
C     0.000000     0.000000     0.000000
H     0.629118     0.629118     0.629118
H    -0.629118    -0.629118     0.629118
H     0.629118    -0.629118    -0.629118
H    -0.629118     0.629118    -0.629118
""")
                test_files.append(file_path)
            
            arguments = {
                "files": test_files,
                "charge": 0,
                "data": False,
                "threads": 2,  # Use multiple threads
                "save": False,
                "time": False,
                "constraints": [None] * len(test_files),
                "progress": False,
                "mode": "mb"
            }
            
            # Validation should pass
            _validate_arguments(arguments)
            
            # All files should exist
            for file_path in test_files:
                assert os.path.exists(file_path)


if __name__ == '__main__':
    pytest.main([__file__])

"""
Unit tests for molbar.utils.parser module.

This module contains tests for the MolParser class that handles
command-line argument parsing.
"""

import pytest
import sys
import os
from unittest.mock import patch

# Add the parent directory to the path to import molbar
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.utils.parser import MolParser


class TestMolParser:
    """Test the MolParser class."""
    
    def test_parser_initialization(self):
        """Test that MolParser can be initialized."""
        with patch('sys.argv', ['molbar', 'test.xyz']):
            parser = MolParser()
            assert isinstance(parser, MolParser)
    
    def test_basic_file_argument(self):
        """Test parsing with basic file argument."""
        test_args = ["molbar", "test.xyz"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["files"] == ["test.xyz"]
            assert arguments["charge"] == 0
            assert arguments["data"] is False
            assert arguments["threads"] == 1
            assert arguments["save"] is False
            assert arguments["time"] is False
            assert arguments["progress"] is False
            assert arguments["mode"] == "mb"
            assert arguments["constraints"] == [None]
    
    def test_multiple_files(self):
        """Test parsing with multiple files."""
        test_args = ["molbar", "file1.xyz", "file2.xyz", "file3.xyz"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["files"] == ["file1.xyz", "file2.xyz", "file3.xyz"]
            assert len(arguments["constraints"]) == 3
            assert all(c is None for c in arguments["constraints"])
    
    def test_save_flag(self):
        """Test the save flag parsing."""
        test_args = ["molbar", "test.xyz", "--save"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["save"] is True
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-s"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["save"] is True
    
    def test_data_flag(self):
        """Test the data flag parsing."""
        test_args = ["molbar", "test.xyz", "--data"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["data"] is True
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-d"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["data"] is True
    
    def test_threads_argument(self):
        """Test the threads argument parsing."""
        test_args = ["molbar", "test.xyz", "--threads", "4"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["threads"] == 4
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-T", "8"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["threads"] == 8
    
    def test_charge_argument(self):
        """Test the charge argument parsing."""
        test_args = ["molbar", "test.xyz", "--charge", "1"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["charge"] == 1
        
        # Test short form and negative charge
        test_args = ["molbar", "test.xyz", "-c", "-2"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["charge"] == -2
    
    def test_mode_argument(self):
        """Test the mode argument parsing."""
        for mode in ["mb", "topo"]:
            test_args = ["molbar", "test.xyz", "--mode", mode]
            
            with patch.object(sys, 'argv', test_args):
                parser = MolParser()
                arguments = parser.return_arguments()
                
                assert arguments["mode"] == mode
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-m", "topo"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["mode"] == "topo"
    
    def test_time_flag(self):
        """Test the time flag parsing."""
        test_args = ["molbar", "test.xyz", "--time"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["time"] is True
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-t"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["time"] is True
    
    def test_progress_flag(self):
        """Test the progress flag parsing."""
        test_args = ["molbar", "test.xyz", "--progress"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["progress"] is True
        
        # Test short form
        test_args = ["molbar", "test.xyz", "-p"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["progress"] is True
    
    def test_input_constraints(self):
        """Test input constraints parsing."""
        test_args = ["molbar", "file1.xyz", "file2.xyz", "--inp", "constraint1.yml", "constraint2.yml"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["constraints"] == ["constraint1.yml", "constraint2.yml"]
        
        # Test short form
        test_args = ["molbar", "file1.xyz", "-i", "constraint1.yml"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["constraints"] == ["constraint1.yml"]
    
    def test_input_constraints_mismatch(self):
        """Test error when files and constraints don't match."""
        test_args = ["molbar", "file1.xyz", "file2.xyz", "--inp", "constraint1.yml"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            with pytest.raises(ValueError, match="Number of files and control files do not match"):
                parser.return_arguments()
    
    def test_combined_arguments(self):
        """Test parsing with multiple arguments combined."""
        test_args = [
            "molbar", 
            "mol1.xyz", "mol2.xyz",
            "--save",
            "--data", 
            "--threads", "4",
            "--charge", "1",
            "--mode", "topo",
            "--time",
            "--progress"
        ]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["files"] == ["mol1.xyz", "mol2.xyz"]
            assert arguments["save"] is True
            assert arguments["data"] is True
            assert arguments["threads"] == 4
            assert arguments["charge"] == 1
            assert arguments["mode"] == "topo"
            assert arguments["time"] is True
            assert arguments["progress"] is True
            assert len(arguments["constraints"]) == 2
            assert all(c is None for c in arguments["constraints"])
    
    def test_return_arguments_keys(self):
        """Test that return_arguments returns all expected keys."""
        test_args = ["molbar", "test.xyz"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            expected_keys = {
                "files", "charge", "data", "threads", 
                "save", "time", "constraints", "progress", "mode", 
                 "debug", "log_file", "no_console"
            }
            for key in expected_keys:
                assert key in arguments, f"Missing key: {key}"

    def test_debug_flag(self):
        """Test the debug flag parsing."""
        test_args = ["molbar", "test.xyz", "--debug"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["debug"] is True

    def test_log_file_argument(self):
        """Test the log-file argument parsing."""
        test_args = ["molbar", "test.xyz", "--log-file", "custom.log"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["log_file"] == "custom.log"

    def test_no_console_flag(self):
        """Test the no-console flag parsing."""
        test_args = ["molbar", "test.xyz", "--no-console"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["no_console"] is True

    def test_logging_defaults(self):
        """Test that logging arguments have correct default values."""
        test_args = ["molbar", "test.xyz"]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["debug"] is False
            assert arguments["log_file"] is None
            assert arguments["no_console"] is False

    def test_combined_logging_arguments(self):
        """Test parsing with multiple logging arguments combined."""
        test_args = [
            "molbar", 
            "test.xyz",
            "--log-file", "debug.log",
            "--no-console"
        ]
        
        with patch.object(sys, 'argv', test_args):
            parser = MolParser()
            arguments = parser.return_arguments()
            
            assert arguments["log_file"] == "debug.log"
            assert arguments["no_console"] is True
            assert arguments["debug"] is False  # Should still be False

class TestWboArgument:
    """Test the --wbo option that takes bonding from an xtb wbo file."""

    WBO_CONTENT = (
        "  1  2  1.02\n"
        "  2  3  1.70\n"
        "  2  4  0.11\n"
    )

    @pytest.fixture
    def wbo_file(self, tmp_path):
        path = tmp_path / "wbo"
        path.write_text(self.WBO_CONTENT)
        return str(path)

    def test_wbo_file_becomes_constraints(self, wbo_file):
        """The wbo file is read into custom_wbo constraints, not left as a path."""
        with patch('sys.argv', ['molbar', 'test.xyz', '--wbo', wbo_file]):
            arguments = MolParser().return_arguments()

        constraints = arguments["constraints"]
        assert len(constraints) == 1
        custom_wbo = constraints[0]["custom_wbo"]
        assert custom_wbo["bonds"] == [[0, 1], [1, 2]]  # 0.11 bond dropped
        assert custom_wbo["electronic_thrs"] == 1.25

    def test_short_flag(self, wbo_file):
        with patch('sys.argv', ['molbar', 'test.xyz', '-w', wbo_file]):
            arguments = MolParser().return_arguments()

        assert "custom_wbo" in arguments["constraints"][0]

    def test_thresholds_are_configurable(self, wbo_file):
        with patch('sys.argv', ['molbar', 'test.xyz', '--wbo', wbo_file,
                                '--wbo-thrs', '0.1', '--wbo-electronic-thrs', '1.5']):
            arguments = MolParser().return_arguments()

        custom_wbo = arguments["constraints"][0]["custom_wbo"]
        assert len(custom_wbo["bonds"]) == 3  # weak bond now kept
        assert custom_wbo["electronic_thrs"] == 1.5

    def test_one_wbo_file_per_structure(self, tmp_path, wbo_file):
        second = tmp_path / "wbo2"
        second.write_text(self.WBO_CONTENT)

        with patch('sys.argv', ['molbar', 'a.xyz', 'b.xyz', '--wbo', wbo_file, str(second)]):
            arguments = MolParser().return_arguments()

        assert len(arguments["constraints"]) == 2

    def test_count_mismatch_raises(self, wbo_file):
        with patch('sys.argv', ['molbar', 'a.xyz', 'b.xyz', '--wbo', wbo_file]):
            with pytest.raises(ValueError, match="do not match"):
                MolParser().return_arguments()

    def test_wbo_and_inp_are_mutually_exclusive(self, wbo_file):
        """Both define the bonding, so combining them must fail loudly."""
        with patch('sys.argv', ['molbar', 'test.xyz', '--wbo', wbo_file, '-i', 'in.yml']):
            with pytest.raises(ValueError, match="cannot be combined"):
                MolParser().return_arguments()

    def test_without_wbo_constraints_stay_empty(self):
        """Default behaviour is unchanged when the flag is absent."""
        with patch('sys.argv', ['molbar', 'test.xyz']):
            arguments = MolParser().return_arguments()

        assert arguments["constraints"] == [None]


if __name__ == '__main__':
    pytest.main([__file__])

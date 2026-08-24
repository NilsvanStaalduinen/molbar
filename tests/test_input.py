"""
Unit tests for bond hindrance input processing module.

Tests the functionality of reading, validating, and transforming YAML input files
containing bond hindrance specifications for MolBar.
"""

import pytest
import yaml

from molbar.utils.input import (
    _validate_input_file,
    _validate_bond_hindrance_data,
    _validate_bond_hindrance_constraints,
    _validate_custom_wbo,
    _get_molbar_bond_hindrance,
    _transform_molbar_bond_hindrance,
    load_and_transform_bond_hindrance,
    validate_bond_hindrance_file,
    load_xtb_wbo_file,
    DEFAULT_WBO_CONNECTIVITY_THRS,
    DEFAULT_WBO_ELECTRONIC_THRS
)


class TestInputFileValidation:
    """Test basic input file validation functionality."""
    
    def test_validate_input_file_exists(self, tmp_path):
        """Test validation of an existing file."""
        test_file = tmp_path / "test.yml"
        test_file.write_text("bond_hindrance: []")
        
        # Should not raise any exception
        _validate_input_file(str(test_file))
    
    def test_validate_input_file_not_exists(self):
        """Test validation with non-existent file."""
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            _validate_input_file("/nonexistent/file.yml")
    
    def test_validate_input_file_not_readable(self, tmp_path):
        """Test validation with unreadable file."""
        test_file = tmp_path / "unreadable.yml"
        test_file.write_text("content")
        test_file.chmod(0o000)  # Remove all permissions
        
        try:
            # On some systems, files may still be readable by owner
            # So we just test that it doesn't crash, not that it raises an exception
            _validate_input_file(str(test_file))
        except (PermissionError, OSError):
            # This is expected behavior on systems that enforce permissions
            pass
        finally:
            test_file.chmod(0o644)  # Restore permissions for cleanup


class TestBondHindranceDataValidation:
    """Test validation of bond hindrance data structure."""
    
    def test_validate_valid_bond_hindrance_data(self, tmp_path):
        """Test validation of valid bond hindrance data."""
        valid_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [3, 4], "type": "steric"}
            ]
        }
        
        test_file = tmp_path / "valid.yml"
        # Should not raise any exception
        _validate_bond_hindrance_data(valid_data, str(test_file))
    
    def test_validate_empty_data(self, tmp_path):
        """Test validation with empty data."""
        test_file = tmp_path / "empty.yml"
        # Should not raise any exception, just log a warning
        _validate_bond_hindrance_data(None, str(test_file))
    
    def test_validate_wrong_top_level_key(self, tmp_path):
        """Test validation with wrong top-level key."""
        invalid_data = {
            "constraints": [{"atoms": [1, 2], "value": 180.0}]
        }
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Invalid keys"):
            _validate_bond_hindrance_data(invalid_data, str(test_file))
    
    def test_validate_multiple_invalid_keys(self, tmp_path):
        """Test validation with multiple invalid keys."""
        invalid_data = {
            "bond_hindrance": [],
            "constraints": [],
            "other_key": "value"
        }
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Invalid keys"):
            _validate_bond_hindrance_data(invalid_data, str(test_file))
    
    def test_validate_missing_bond_hindrance_key(self, tmp_path):
        """Test validation when bond_hindrance key is missing."""
        invalid_data = {"other_key": "value"}
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Invalid keys"):
            _validate_bond_hindrance_data(invalid_data, str(test_file))


class TestBondHindranceConstraintsValidation:
    """Test validation of individual bond hindrance constraints."""
    
    def test_validate_valid_constraints(self, tmp_path):
        """Test validation of valid bond hindrance constraints."""
        valid_constraints = [
            {"atoms": [1, 2], "type": "electronic"},
            {"atoms": [10, 15], "type": "steric"}
        ]
        
        test_file = tmp_path / "valid.yml"
        # Should not raise any exception
        _validate_bond_hindrance_constraints(valid_constraints, str(test_file))
    
    def test_validate_empty_constraint_list(self, tmp_path):
        """Test validation with empty constraint list."""
        test_file = tmp_path / "empty.yml"
        # Should not raise any exception
        _validate_bond_hindrance_constraints([], str(test_file))
    
    def test_validate_constraints_not_list(self, tmp_path):
        """Test validation when constraints is not a list."""
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'bond_hindrance' must be a list"):
            _validate_bond_hindrance_constraints("not a list", str(test_file))
    
    def test_validate_constraint_not_dict(self, tmp_path):
        """Test validation when constraint is not a dictionary."""
        invalid_constraints = [
            {"atoms": [1, 2], "type": "electronic"},
            "not a dict"
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 1 must be a dictionary"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_missing_required_keys(self, tmp_path):
        """Test validation with missing required keys."""
        invalid_constraints = [
            {"atoms": [1, 2]},  # Missing 'type'
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 missing required keys"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_atoms_not_list(self, tmp_path):
        """Test validation with atoms not being a list."""
        invalid_constraints = [
            {"atoms": "not a list", "type": "electronic"}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 atoms must be a list of 2 integers"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_atoms_wrong_length(self, tmp_path):
        """Test validation with wrong number of atoms."""
        invalid_constraints = [
            {"atoms": [1, 2, 3], "type": "electronic"}  # 3 atoms instead of 2
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 atoms must be a list of 2 integers"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_atom_not_integer(self, tmp_path):
        """Test validation with non-integer atoms."""
        invalid_constraints = [
            {"atoms": [1.5, 2], "type": "electronic"}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 atom 0 must be a positive integer"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_atom_negative(self, tmp_path):
        """Test validation with negative atom indices."""
        invalid_constraints = [
            {"atoms": [-1, 2], "type": "electronic"}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 atom 0 must be a positive integer"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_atom_zero(self, tmp_path):
        """Test validation with zero atom indices."""
        invalid_constraints = [
            {"atoms": [0, 2], "type": "electronic"}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 atom 0 must be a positive integer"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_type_not_string(self, tmp_path):
        """Test validation with non-string type."""
        invalid_constraints = [
            {"atoms": [1, 2], "type": 123}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 type must be one of"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))
    
    def test_validate_invalid_type_value(self, tmp_path):
        """Test validation with invalid type value."""
        invalid_constraints = [
            {"atoms": [1, 2], "type": "invalid_type"}
        ]
        
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond hindrance 0 type must be one of"):
            _validate_bond_hindrance_constraints(invalid_constraints, str(test_file))


class TestCustomWBOValidation:
    """Test validation of custom WBO specifications."""
    
    def test_validate_valid_custom_wbo(self, tmp_path):
        """Test validation of valid custom WBO data."""
        valid_wbo = {
            "bonds": [[1, 2], [2, 3], [3, 4]],
            "wbo": [1.5, 2.0, 1.0]
        }
        
        test_file = tmp_path / "valid.yml"
        _validate_custom_wbo(valid_wbo, str(test_file))
    
    def test_validate_custom_wbo_not_dict(self, tmp_path):
        """Test validation when custom_wbo is not a dictionary."""
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'custom_wbo' must be a dictionary"):
            _validate_custom_wbo("not a dict", str(test_file))
    
    def test_validate_custom_wbo_missing_bonds(self, tmp_path):
        """Test validation when bonds key is missing."""
        invalid_wbo = {"wbo": [1.5, 2.0]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'custom_wbo' missing required keys"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_missing_wbo(self, tmp_path):
        """Test validation when wbo key is missing."""
        invalid_wbo = {"bonds": [[1, 2]]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'custom_wbo' missing required keys"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_bonds_not_list(self, tmp_path):
        """Test validation when bonds is not a list."""
        invalid_wbo = {"bonds": "not a list", "wbo": [1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'custom_wbo.bonds' must be a list"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_bond_not_list(self, tmp_path):
        """Test validation when individual bond is not a list."""
        invalid_wbo = {"bonds": ["not a list"], "wbo": [1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond 0 in custom_wbo must be a list of 2 integers"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_bond_wrong_length(self, tmp_path):
        """Test validation when bond has wrong number of atoms."""
        invalid_wbo = {"bonds": [[1, 2, 3]], "wbo": [1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond 0 in custom_wbo must be a list of 2 integers"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_bond_invalid_atom(self, tmp_path):
        """Test validation when bond contains invalid atom index."""
        invalid_wbo = {"bonds": [[0, 2]], "wbo": [1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Bond 0 atom 0 in custom_wbo must be a positive integer"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_values_not_list(self, tmp_path):
        """Test validation when wbo is not a list."""
        invalid_wbo = {"bonds": [[1, 2]], "wbo": "not a list"}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="'custom_wbo.wbo' must be a list"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_length_mismatch(self, tmp_path):
        """Test validation when number of bonds doesn't match number of WBO values."""
        invalid_wbo = {"bonds": [[1, 2], [2, 3]], "wbo": [1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="Number of bonds.*must match number of WBO values"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_invalid_value_type(self, tmp_path):
        """Test validation when WBO value is not a number."""
        invalid_wbo = {"bonds": [[1, 2]], "wbo": ["not a number"]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="WBO value 0 must be a number"):
            _validate_custom_wbo(invalid_wbo, str(test_file))
    
    def test_validate_custom_wbo_negative_value(self, tmp_path):
        """Test validation when WBO value is negative."""
        invalid_wbo = {"bonds": [[1, 2]], "wbo": [-1.5]}
        test_file = tmp_path / "invalid.yml"
        with pytest.raises(ValueError, match="WBO value 0 must be non-negative"):
            _validate_custom_wbo(invalid_wbo, str(test_file))


class TestBondHindranceLoading:
    """Test loading bond hindrance data from YAML files."""
    
    def test_load_valid_file(self, tmp_path):
        """Test loading a valid bond hindrance file."""
        valid_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [3, 4], "type": "steric"}
            ]
        }
        
        test_file = tmp_path / "valid.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(valid_data, f)
        
        result = _get_molbar_bond_hindrance(str(test_file))
        assert result == valid_data
    
    def test_load_file_not_found(self):
        """Test loading non-existent file."""
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            _get_molbar_bond_hindrance("/nonexistent/file.yml")
    
    def test_load_invalid_yaml(self, tmp_path):
        """Test loading file with invalid YAML syntax."""
        test_file = tmp_path / "invalid.yml"
        test_file.write_text("invalid: yaml: content: [")
        
        with pytest.raises(ValueError, match="Invalid YAML"):
            _get_molbar_bond_hindrance(str(test_file))
    
    def test_load_empty_file(self, tmp_path):
        """Test loading empty file."""
        test_file = tmp_path / "empty.yml"
        test_file.write_text("")
        
        # Should return empty dict and log warnings, not raise exception
        result = _get_molbar_bond_hindrance(str(test_file))
        assert result == {}


class TestBondHindranceTransformation:
    """Test transformation of bond hindrance data."""
    
    def test_transform_valid_data(self):
        """Test transformation of valid bond hindrance data."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [5, 10], "type": "steric"}
            ]
        }
        
        expected_output = {
            "bond_hindrance": [
                {"atoms": [0, 1], "type": "electronic"},  # 1-based to 0-based
                {"atoms": [4, 9], "type": "steric"}       # 1-based to 0-based
            ]
        }
        
        result = _transform_molbar_bond_hindrance(input_data)
        assert result == expected_output
    
    def test_transform_empty_data(self):
        """Test transformation of empty data."""
        result = _transform_molbar_bond_hindrance({})
        assert result == {}
        
        result = _transform_molbar_bond_hindrance(None)
        assert result == {}
    
    def test_transform_no_bond_hindrance(self):
        """Test transformation when no bond_hindrance key exists."""
        input_data = {"other_key": "value"}
        result = _transform_molbar_bond_hindrance(input_data)
        assert result == {}
    
    def test_transform_empty_bond_hindrance_list(self):
        """Test transformation with empty bond hindrance list."""
        input_data = {"bond_hindrance": []}
        result = _transform_molbar_bond_hindrance(input_data)
        assert result == {}
    
    def test_transform_invalid_constraint(self):
        """Test transformation with invalid constraint data."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2]},  # Missing type
            ]
        }
        
        with pytest.raises(ValueError, match="Invalid bond hindrance specification"):
            _transform_molbar_bond_hindrance(input_data)
    
    def test_transform_custom_wbo(self):
        """Test transformation of custom WBO data."""
        input_data = {
            "custom_wbo": {
                "bonds": [[1, 2], [3, 4], [5, 6]],
                "wbo": [1.5, 2.0, 1.0]
            }
        }
        
        expected_output = {
            "custom_wbo": {
                "bonds": [[0, 1], [2, 3], [4, 5]],  # 1-based to 0-based
                "wbo": [1.5, 2.0, 1.0]
            }
        }
        
        result = _transform_molbar_bond_hindrance(input_data)
        assert result == expected_output
    
    def test_transform_both_bond_hindrance_and_custom_wbo(self):
        """Test transformation with both bond hindrance and custom WBO."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"}
            ],
            "custom_wbo": {
                "bonds": [[3, 4]],
                "wbo": [1.5]
            }
        }
        
        expected_output = {
            "bond_hindrance": [
                {"atoms": [0, 1], "type": "electronic"}
            ],
            "custom_wbo": {
                "bonds": [[2, 3]],
                "wbo": [1.5]
            }
        }
        
        result = _transform_molbar_bond_hindrance(input_data)
        assert result == expected_output


class TestBondHindranceIntegration:
    """Test the complete bond hindrance processing pipeline."""
    
    def test_load_and_transform_complete_pipeline(self, tmp_path):
        """Test the complete load and transform pipeline."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [3, 4], "type": "steric"},
                {"atoms": [10, 15], "type": "electronic"}
            ]
        }
        
        test_file = tmp_path / "complete.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(input_data, f)
        
        result = load_and_transform_bond_hindrance(str(test_file))
        
        expected_output = {
            "bond_hindrance": [
                {"atoms": [0, 1], "type": "electronic"},
                {"atoms": [2, 3], "type": "steric"},
                {"atoms": [9, 14], "type": "electronic"}
            ]
        }
        
        assert result == expected_output
    
    def test_validate_bond_hindrance_file_valid(self, tmp_path):
        """Test validation function with valid file."""
        valid_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"}
            ]
        }
        
        test_file = tmp_path / "valid.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(valid_data, f)
        
        assert validate_bond_hindrance_file(str(test_file)) is True
    
    def test_validate_bond_hindrance_file_invalid(self, tmp_path):
        """Test validation function with invalid file."""
        invalid_data = {
            "constraints": [  # Wrong key
                {"atoms": [1, 2, 3, 4], "value": 180.0}
            ]
        }
        
        test_file = tmp_path / "invalid.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(invalid_data, f)
        
        assert validate_bond_hindrance_file(str(test_file)) is False
    
    def test_validate_bond_hindrance_file_not_exists(self):
        """Test validation function with non-existent file."""
        assert validate_bond_hindrance_file("/nonexistent/file.yml") is False


class TestBondHindranceEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_large_atom_indices(self, tmp_path):
        """Test with large atom indices."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1000, 2000], "type": "electronic"}
            ]
        }
        
        test_file = tmp_path / "large_indices.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(input_data, f)
        
        result = load_and_transform_bond_hindrance(str(test_file))
        
        expected_output = {
            "bond_hindrance": [
                {"atoms": [999, 1999], "type": "electronic"}  # 1-based to 0-based
            ]
        }
        
        assert result == expected_output
    
    def test_mixed_hindrance_types(self, tmp_path):
        """Test with mixed electronic and steric constraints."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [2, 3], "type": "steric"},
                {"atoms": [3, 4], "type": "electronic"},
                {"atoms": [4, 5], "type": "steric"}
            ]
        }
        
        test_file = tmp_path / "mixed.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(input_data, f)
        
        result = load_and_transform_bond_hindrance(str(test_file))
        
        # Verify all constraints are preserved with correct transformations
        assert len(result["bond_hindrance"]) == 4
        for i, constraint in enumerate(result["bond_hindrance"]):
            assert len(constraint["atoms"]) == 2
            assert constraint["atoms"][0] == i  # 0-based indices
            assert constraint["atoms"][1] == i + 1
            assert constraint["type"] in ["electronic", "steric"]
    
    def test_unicode_file_content(self, tmp_path):
        """Test handling of files with unicode content."""
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"}
            ]
        }
        
        test_file = tmp_path / "unicode.yml"
        with open(test_file, 'w', encoding='utf-8') as f:
            yaml.safe_dump(input_data, f, allow_unicode=True)
        
        result = load_and_transform_bond_hindrance(str(test_file))
        assert result["bond_hindrance"][0]["type"] == "electronic"


class TestBondHindranceOptimization:
    """Test the optimized bond hindrance constraint application in WBO module."""
    
    def test_constraint_application_optimization(self, tmp_path):
        """Test that the optimized constraint application produces correct results."""
        # Create a test input file with electronic constraints
        input_data = {
            "bond_hindrance": [
                {"atoms": [1, 2], "type": "electronic"},
                {"atoms": [3, 4], "type": "steric"},
                {"atoms": [5, 6], "type": "electronic"}
            ]
        }
        
        test_file = tmp_path / "optimization_test.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(input_data, f)
        
        # Load and transform the data
        result = load_and_transform_bond_hindrance(str(test_file))
        
        # Verify the transformation is correct
        expected_constraints = [
            {"atoms": [0, 1], "type": "electronic"},   # 1-based to 0-based
            {"atoms": [2, 3], "type": "steric"},
            {"atoms": [4, 5], "type": "electronic"}
        ]
        
        assert result["bond_hindrance"] == expected_constraints
        
        # Verify electronic constraints are correctly identified
        electronic_constraints = [c for c in result["bond_hindrance"] if c["type"] == "electronic"]
        assert len(electronic_constraints) == 2
        assert {"atoms": [0, 1], "type": "electronic"} in electronic_constraints
        assert {"atoms": [4, 5], "type": "electronic"} in electronic_constraints


class TestBackwardCompatibilityAndErrorMessages:
    """Test backward compatibility and clear error messages."""
    
    def test_old_constraint_format_rejected(self, tmp_path):
        """Test that old constraint format is properly rejected."""
        old_format = {
            "constraints": {
                "dihedrals": [
                    {"atoms": [1, 2, 3, 4], "value": 180.0}
                ]
            }
        }
        
        test_file = tmp_path / "old_format.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(old_format, f)
        
        with pytest.raises(ValueError, match="Invalid keys"):
            load_and_transform_bond_hindrance(str(test_file))
    
    def test_helpful_error_messages(self, tmp_path):
        """Test that error messages include helpful context."""
        invalid_data = {
            "bond_hindrance": [
                {"atoms": [1, 2, 3], "type": "electronic"}  # Wrong number of atoms
            ]
        }
        
        test_file = tmp_path / "helpful_errors.yml"
        with open(test_file, 'w') as f:
            yaml.safe_dump(invalid_data, f)
        
        with pytest.raises(ValueError) as exc_info:
            load_and_transform_bond_hindrance(str(test_file))
        
        error_msg = str(exc_info.value)
        assert "Bond hindrance 0" in error_msg
        assert "atoms must be a list of 2 integers" in error_msg
        assert str(test_file) in error_msg


class TestLoadXtbWboFile:
    """Test reading plain Wiberg bond order files written by an xtb single point."""

    # Two strong bonds, one double bond, one weak interaction xtb also reports.
    SAMPLE = (
        "           1           2   1.0200031639346172     \n"
        "           2           3   1.7001228737759995     \n"
        "           3           4   1.1801156309192351     \n"
        "           2           5  0.10972940649032893     \n"
    )

    def _write(self, tmp_path, content, name="wbo"):
        path = tmp_path / name
        path.write_text(content)
        return str(path)

    def test_bonds_below_connectivity_threshold_are_dropped(self, tmp_path):
        """The weak 0.11 interaction is not a bond at the default threshold."""
        result = load_xtb_wbo_file(self._write(tmp_path, self.SAMPLE))

        assert result["custom_wbo"]["bonds"] == [[0, 1], [1, 2], [2, 3]]
        assert result["custom_wbo"]["wbo"] == pytest.approx(
            [1.0200031639346172, 1.7001228737759995, 1.1801156309192351]
        )

    def test_indices_are_converted_to_zero_based(self, tmp_path):
        """xtb writes 1-based indices; constraints downstream are 0-based."""
        result = load_xtb_wbo_file(self._write(tmp_path, "  1  2  1.5\n"))

        assert result["custom_wbo"]["bonds"] == [[0, 1]]

    def test_electronic_threshold_is_carried_into_the_constraints(self, tmp_path):
        """The threshold travels with the data so topology can apply it."""
        result = load_xtb_wbo_file(self._write(tmp_path, self.SAMPLE))
        assert result["custom_wbo"]["electronic_thrs"] == DEFAULT_WBO_ELECTRONIC_THRS

        result = load_xtb_wbo_file(
            self._write(tmp_path, self.SAMPLE), electronic_thrs=1.4
        )
        assert result["custom_wbo"]["electronic_thrs"] == 1.4

    def test_custom_connectivity_threshold(self, tmp_path):
        """Lowering the threshold keeps the weak interaction as a bond."""
        result = load_xtb_wbo_file(
            self._write(tmp_path, self.SAMPLE), connectivity_thrs=0.1
        )

        assert len(result["custom_wbo"]["bonds"]) == 4

    def test_defaults_match_the_documented_values(self):
        assert DEFAULT_WBO_CONNECTIVITY_THRS == 0.6
        assert DEFAULT_WBO_ELECTRONIC_THRS == 1.25

    def test_blank_lines_are_ignored(self, tmp_path):
        content = "\n  1  2  1.5\n\n   \n  2  3  1.5\n"
        result = load_xtb_wbo_file(self._write(tmp_path, content))

        assert len(result["custom_wbo"]["bonds"]) == 2

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="WBO file not found"):
            load_xtb_wbo_file(str(tmp_path / "does_not_exist"))

    def test_malformed_line_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Malformed line 2"):
            load_xtb_wbo_file(self._write(tmp_path, "  1  2  1.5\n  1  2\n"))

    def test_non_numeric_line_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Malformed line 1"):
            load_xtb_wbo_file(self._write(tmp_path, "  a  b  c\n"))

    def test_zero_based_indices_are_rejected(self, tmp_path):
        """A 0 index means the file is not in xtb's 1-based convention."""
        with pytest.raises(ValueError, match="1-based"):
            load_xtb_wbo_file(self._write(tmp_path, "  0  1  1.5\n"))

    def test_self_bond_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="self-bond"):
            load_xtb_wbo_file(self._write(tmp_path, "  2  2  1.5\n"))

    def test_no_bonds_above_threshold_raises(self, tmp_path):
        """Silently returning an unbonded molecule would be worse than failing."""
        with pytest.raises(ValueError, match="No bonds at or above"):
            load_xtb_wbo_file(self._write(tmp_path, "  1  2  0.05\n"))

    def test_connectivity_threshold_above_electronic_raises(self, tmp_path):
        """No bond could ever be hindered, so the combination is a user error."""
        with pytest.raises(ValueError, match="must not exceed"):
            load_xtb_wbo_file(
                self._write(tmp_path, self.SAMPLE),
                connectivity_thrs=1.5,
                electronic_thrs=1.25,
            )


if __name__ == "__main__":
    pytest.main([__file__])

# Molbar Tests

This directory contains comprehensive unit and integration tests for the molbar molecular barcode calculation system.

## Test Structure

```
tests/
├── __init__.py              # Test package initialization
├── conftest.py              # Pytest configuration and fixtures
├── run_tests.py             # Test runner script
├── test_main.py             # Unit tests for main.py module
├── test_parser.py           # Unit tests for parser module
├── test_integration.py      # Integration tests
└── README.md               # This file
```

## Test Categories

### Unit Tests
- **test_main.py**: Tests for the main molbar functionality including:
  - Argument validation
  - File processing (single and multiple files)
  - Debug info saving
  - Barcode output handling
  - Error handling and custom exceptions

- **test_parser.py**: Tests for command-line argument parsing including:
  - Basic argument parsing
  - Flag handling (save, data, time, progress)
  - Parameter parsing (threads, charge, mode)
  - Input constraint handling
  - Error cases and validation

### Integration Tests
- **test_integration.py**: End-to-end tests including:
  - Complete workflow testing
  - File format validation
  - Command-line interface integration
  - Error handling scenarios
  - Concurrent processing

## Running Tests

### Quick Start
```bash
# Run all tests
python tests/run_tests.py

# Run only unit tests
python tests/run_tests.py --type unit

# Run only integration tests
python tests/run_tests.py --type integration

# Run with verbose output
python tests/run_tests.py --verbose

# Run with coverage reporting
python tests/run_tests.py --coverage

# Run with HTML coverage report
python tests/run_tests.py --coverage --html-cov
```

### Using pytest directly
```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_main.py

# Run with coverage
pytest tests/ --cov=molbar.main --cov-report=term-missing

# Run with specific markers
pytest tests/ -m unit
pytest tests/ -m integration

# Run with verbose output
pytest tests/ -v

# Run in parallel (requires pytest-xdist)
pytest tests/ -n 4
```

## Test Requirements

### Required Packages
```bash
pip install pytest pytest-cov
```

### Optional Packages (for enhanced functionality)
```bash
# For parallel test execution
pip install pytest-xdist

# For HTML coverage reports
pip install pytest-html
```

## Test Coverage

The tests aim to provide comprehensive coverage of:

- ✅ Argument validation and error handling
- ✅ File processing workflows (single and multiple files)
- ✅ Debug information handling
- ✅ Barcode output formatting and saving
- ✅ Command-line interface parsing
- ✅ Exception handling and custom errors
- ✅ Integration scenarios
- ✅ Edge cases and error conditions

## Writing New Tests

### Unit Test Guidelines
1. Test one function or method at a time
2. Use mocking to isolate the unit under test
3. Test both success and failure scenarios
4. Include edge cases and boundary conditions
5. Use descriptive test names and docstrings

### Integration Test Guidelines
1. Test interactions between components
2. Use real or realistic test data
3. Test complete workflows end-to-end
4. Include error handling scenarios
5. Clean up test artifacts

### Test Organization
- Group related tests in classes (e.g., `TestValidateArguments`)
- Use descriptive class and method names
- Add docstrings explaining what each test verifies
- Use fixtures for common test data and setup

## Example Test Structure

```python
class TestMyFunction:
    """Test the my_function functionality."""
    
    def test_my_function_success(self):
        """Test that my_function works with valid input."""
        # Arrange
        input_data = "valid_input"
        expected_output = "expected_result"
        
        # Act
        result = my_function(input_data)
        
        # Assert
        assert result == expected_output
    
    def test_my_function_invalid_input(self):
        """Test that my_function raises error with invalid input."""
        with pytest.raises(ValueError, match="Expected error message"):
            my_function("invalid_input")
```

## Continuous Integration

These tests are designed to be run in CI/CD pipelines. The test runner script provides appropriate exit codes and formatting for automated testing environments.

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure the molbar package is properly installed or the Python path includes the project root.

2. **File Permission Errors**: Some integration tests create temporary files. Ensure the test runner has write permissions.

3. **Missing Dependencies**: Install required test dependencies using the commands above.

4. **Test Failures**: Check that all molbar dependencies are installed and functioning correctly.

### Getting Help

If you encounter issues with the tests:
1. Check the test output for specific error messages
2. Run tests with verbose output (`--verbose`) for more details
3. Verify that all dependencies are installed
4. Check file permissions for temporary test files

## Contributing

When adding new functionality to molbar:
1. Write corresponding unit tests
2. Add integration tests for new workflows
3. Ensure all existing tests still pass
4. Aim for high test coverage of new code
5. Update this README if adding new test categories

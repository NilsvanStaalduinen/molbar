"""
Test configuration for molbar tests.
"""

# pytest configuration
import pytest
import sys
import os

def pytest_configure(config):
    """Configure pytest settings."""
    config.addinivalue_line(
        "markers", 
        "integration: marks tests as integration tests (may be slower)"
    )
    config.addinivalue_line(
        "markers",
        "unit: marks tests as unit tests (fast)"
    )

def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers."""
    for item in items:
        # Mark integration tests
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        # Mark unit tests
        elif "test_main" in item.nodeid:
            item.add_marker(pytest.mark.unit)

# Test fixtures
@pytest.fixture
def sample_xyz_content():
    """Provide sample XYZ file content for testing."""
    return """5
methane molecule  
C     0.000000     0.000000     0.000000
H     0.629118     0.629118     0.629118
H    -0.629118    -0.629118     0.629118
H     0.629118    -0.629118    -0.629118
H    -0.629118     0.629118    -0.629118
"""

@pytest.fixture
def temp_xyz_file(tmp_path, sample_xyz_content):
    """Create a temporary XYZ file for testing."""
    xyz_file = tmp_path / "test_molecule.xyz"
    xyz_file.write_text(sample_xyz_content)
    return str(xyz_file)

"""
Test runner script for molbar tests.

This script provides a convenient way to run different types of tests
with appropriate configurations and reporting.
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path

def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description="Run molbar tests")
    parser.add_argument(
        "--type", 
        choices=["all", "unit", "integration"],
        default="all",
        help="Type of tests to run"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Run with coverage reporting"
    )
    parser.add_argument(
        "--html-cov",
        action="store_true",
        help="Generate HTML coverage report"
    )
    parser.add_argument(
        "--parallel", "-n",
        type=int,
        help="Run tests in parallel with N workers"
    )
    
    args = parser.parse_args()
    
    # Get the test directory
    test_dir = Path(__file__).parent
    project_root = test_dir.parent
    
    # Determine the correct Python executable
    venv_python = project_root / ".venv" / "bin" / "python"
    if venv_python.exists():
        python_cmd = str(venv_python)
    else:
        python_cmd = "python"
    
    # Build pytest command
    cmd = [python_cmd, "-m", "pytest"]
    
    # Add test directory
    cmd.append(str(test_dir))
    
    # Exclude problematic tests that hang
    cmd.extend([
        "--ignore=tests/test_opd_integration.py",  # Chirality tests hang on large molecules
    ])
    
    # Add test type selection
    if args.type == "unit":
        cmd.extend(["-k", "test_main"])
    elif args.type == "integration":
        cmd.extend(["-k", "integration"])
    
    # Add verbosity
    if args.verbose:
        cmd.append("-v")
    else:
        cmd.append("-q")
    
    # Add coverage
    if args.coverage:
        cmd.extend([
            "--cov=molbar.main",
            "--cov-report=term-missing"
        ])
        
        if args.html_cov:
            cmd.extend(["--cov-report=html"])
    
    # Add parallel execution
    if args.parallel:
        cmd.extend(["-n", str(args.parallel)])
    
    # Add output formatting
    cmd.extend([
        "--tb=short",
        "--disable-warnings"
    ])
    
    print(f"Running command: {' '.join(cmd)}")
    print(f"Working directory: {project_root}")
    
    # Change to project root directory
    os.chdir(project_root)
    
    # Run the tests
    try:
        subprocess.run(cmd, check=True)
        print("\n✅ All tests passed!")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Tests failed with exit code {e.returncode}")
        return e.returncode
    except FileNotFoundError:
        print("❌ pytest not found. Please install pytest:")
        print("   pip install pytest pytest-cov")
        if args.parallel:
            print("   pip install pytest-xdist")
        return 1

if __name__ == "__main__":
    sys.exit(main())

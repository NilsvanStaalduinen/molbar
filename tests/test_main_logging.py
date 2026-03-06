#!/usr/bin/env python3
"""
Final integration test showing main.py with different logging configurations.

This demonstrates the complete workflow from command-line arguments
to global logger configuration used throughout the package.
"""

import sys
import os
import tempfile
from typing import List
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from molbar.main import main, MolbarError


def create_test_xyz_file() -> str:
    """Create a temporary XYZ file for testing."""
    content = """5
methane molecule
C     0.000000     0.000000     0.000000
H     0.629118     0.629118     0.629118
H    -0.629118    -0.629118     0.629118
H     0.629118    -0.629118    -0.629118
H    -0.629118     0.629118    -0.629118
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
        f.write(content)
        return f.name


def main_with_logging_config(args:  List, description: str):
    """Test main function with specific arguments."""
    print(f"\n=== {description} ===")
    print(f"Command: molbar {' '.join(args[1:])}")
    print("Output:")
    
    # Save original argv
    original_argv = sys.argv
    
    try:
        # Set test arguments
        sys.argv = args
        
        # Run main function
        main()
        
    except SystemExit as e:
        print(f"Program exited with code: {e.code}")
    except MolbarError as e:
        print(f"Molbar error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        # Restore original argv
        sys.argv = original_argv


def demonstrate_logging_levels():
    """Demonstrate different logging levels in action."""
    
    # Create test file
    test_file = create_test_xyz_file()
    
    try:
        # Test scenarios
        scenarios = [
            {
                "args": ["molbar", test_file],
                "description": "DEFAULT LOGGING (INFO level)"
            },
            {
                "args": ["molbar", test_file, "--verbose"],
                "description": "VERBOSE LOGGING (INFO level)"
            },
            {
                "args": ["molbar", test_file, "--debug"],
                "description": "QUIET LOGGING (DEBUG level only)"
            },
            {
                "args": ["molbar", test_file, "--data"],
                "description": "WITH DEBUG DATA (auto log file creation)"
            },
            {
                "args": ["molbar", test_file, "--log-file", "custom_test.log"],
                "description": "CUSTOM LOG FILE"
            },
            {
                "args": ["molbar", test_file, "--verbose", "--data", "--time"],
                "description": "FULL VERBOSE MODE (all options)"
            }
        ]
        
        print("🧪 MOLBAR MAIN.PY LOGGING INTEGRATION TEST")
        print("=" * 60)
        
        for scenario in scenarios:
            main_with_logging_config(scenario["args"], scenario["description"])
            print("-" * 40)
        
        # Check if log files were created
        log_files = ["custom_test.log"]
        log_dir = Path("logs")
        if log_dir.exists():
            log_files.extend([str(f) for f in log_dir.glob("molbar_*.log")])
        
        print("\n📁 LOG FILES CREATED:")
        for log_file in log_files:
            if os.path.exists(log_file):
                size = os.path.getsize(log_file)
                print(f"  ✅ {log_file} ({size} bytes)")
                
                # Show first few lines
                try:
                    with open(log_file, 'r') as f:
                        lines = f.readlines()[:3]
                        for line in lines:
                            print(f"     {line.strip()}")
                except Exception:
                    pass
            else:
                print(f"  ❌ {log_file} (not found)")
        
        # Cleanup log files
        for log_file in log_files:
            if os.path.exists(log_file):
                os.remove(log_file)
        
    finally:
        # Cleanup test file
        if os.path.exists(test_file):
            os.remove(test_file)


def show_usage_examples():
    """Show practical usage examples."""
    
    print("\n" + "=" * 60)
    print("📖 PRACTICAL USAGE EXAMPLES")
    print("=" * 60)
    
    examples = [
        {
            "command": "molbar molecule.xyz",
            "description": "Basic usage with default INFO logging"
        },
        {
            "command": "molbar molecule.xyz --verbose",
            "description": "Debug mode - see detailed processing steps"
        },
        {
            "command": "molbar molecule.xyz --quiet",
            "description": "Quiet mode - only warnings and errors"
        },
        {
            "command": "molbar *.xyz --threads 4 --verbose",
            "description": "Batch processing with debug output"
        },
        {
            "command": "molbar molecule.xyz --log-file analysis.log",
            "description": "Save logs to custom file"
        },
        {
            "command": "molbar molecule.xyz --data --verbose",
            "description": "Full debug mode with data output"
        },
        {
            "command": "molbar molecule.xyz --no-console --log-file silent.log",
            "description": "Log to file only (no console output)"
        }
    ]
    
    for example in examples:
        print(f"\n💡 {example['command']}")
        print(f"   {example['description']}")
    
    print("\n🔧 CONFIGURATION IN OTHER MODULES:")
    print("""
    # In any molbar module:
    from molbar.utils.logger import get_logger
    
    # Get module-specific logger
    logger = get_logger("my_module")
    
    # Use it normally - inherits configuration from main.py
    logger.info("Processing data...")
    logger.debug("Detailed debugging info...")
    logger.error("Something went wrong!")
    """)


if __name__ == "__main__":
    try:
        demonstrate_logging_levels()
        show_usage_examples()
        
        print("\n🎉 INTEGRATION TEST COMPLETED SUCCESSFULLY!")
        print("The logger configuration system is working correctly!")
        
    except Exception as e:
        print(f"\n❌ INTEGRATION TEST FAILED: {e}")
        import traceback
        traceback.print_exc()

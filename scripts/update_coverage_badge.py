#!/usr/bin/env python3
"""
Script to automatically update the coverage badge in README.md
Run this after running tests with coverage.
"""

import xml.etree.ElementTree as ET
from pathlib import Path


def get_coverage_percentage():
    """Extract coverage percentage from coverage.xml"""
    coverage_file = Path("coverage.xml")
    if not coverage_file.exists():
        print("No coverage.xml found. Run tests with coverage first:")
        print("python -m pytest --cov=molbar --cov-report=xml")
        return None
    
    try:
        tree = ET.parse(coverage_file)
        root = tree.getroot()
        
        # Find the coverage element
        coverage_elem = root.find(".//coverage")
        if coverage_elem is not None:
            line_rate = float(coverage_elem.get("line-rate", 0))
            return round(line_rate * 100, 1)
        
        # Alternative: look for total coverage in the XML
        for elem in root.iter():
            if elem.tag == "coverage":
                line_rate = float(elem.get("line-rate", 0))
                return round(line_rate * 100, 1)
                
    except ET.ParseError as e:
        print(f"Error parsing coverage.xml: {e}")
        return None
    
    return None


def update_coverage_badge(coverage_percentage):
    """Update the coverage badge in README.md"""
    readme_file = Path("README.md")
    if not readme_file.exists():
        print("README.md not found")
        return False
    
    # Read the README
    with open(readme_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Determine badge color based on coverage
    if coverage_percentage >= 90:
        color = "brightgreen"
    elif coverage_percentage >= 80:
        color = "green"
    elif coverage_percentage >= 70:
        color = "yellowgreen"
    elif coverage_percentage >= 60:
        color = "yellow"
    elif coverage_percentage >= 50:
        color = "orange"
    else:
        color = "red"
    
    # Find and replace the coverage badge line
    lines = content.split('\n')
    updated = False
    
    for i, line in enumerate(lines):
        if 'Coverage' in line and 'img.shields.io/badge/coverage-' in line:
            # Replace the entire line with the new badge
            new_line = f'[![Coverage](https://img.shields.io/badge/coverage-{coverage_percentage}%25-{color}.svg)](./htmlcov/index.html)'
            lines[i] = new_line
            updated = True
            break
    
    if not updated:
        print(f"Coverage badge not found in README.md. Current coverage: {coverage_percentage}%")
        print(f"Suggested badge: [![Coverage](https://img.shields.io/badge/coverage-{coverage_percentage}%25-{color}.svg)](./htmlcov/index.html)")
        return False
    
    # Write the updated README
    new_content = '\n'.join(lines)
    with open(readme_file, "w", encoding="utf-8") as f:
        f.write(new_content)
    
    print(f"Updated coverage badge to {coverage_percentage}% ({color})")
    return True


def main():
    """Main function"""
    coverage = get_coverage_percentage()
    if coverage is not None:
        update_coverage_badge(coverage)
    else:
        print("Failed to get coverage percentage")


if __name__ == "__main__":
    main()

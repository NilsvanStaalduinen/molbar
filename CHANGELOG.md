# Changelog

## [1.1.2] - 2024-07-16

MolBar 1.1.2 is a maintenance release that fixes bugs discovered after the 1.1.1 release and focuses mainly on robustness and stability.

### API Change:
- **Breaking Change**: Moved `idealize_structure_from_file` and `idealize_structure_from_coordinates` from `molbar.barcode` to `molbar.idealize`.
- **Additive Change**: Instead of element symbols, atomic numbers can now be provided to the elements parameter in `get_molbar_from_coordinates` and `get_molbars_from_coordinates`. So ```z = [6, 1, 1, 1, 1] ``` instead of ```["C", "H", "H", "H", "H"]``` is also valid. See documentation for more details.
- **Additive Change**: The `molbar` package now includes three scripts that can be used as command-line tools. The latter two scripts are commonly used during the development of MolBar, which is why they have been included:
  1. `ensplit ensemble.xyz` - Splits an ensemble file into multiple files, each containing structures with the same unique MolBar.
  2. `princax coord.xyz` - Aligns the structure to its principal axes.
  3. `invstruc coord.xyz` - Mirrors the structure to yield the enantiomer.

### Main Changes:
- **Resolved Issue #152**: Improved error management in `get_molbar_from_coordinates`. Previously, running:
  ```python
  from molbar.barcode import get_molbar_from_coordinates

  # methane
  pos = np.random.random((5,3)) # Cartesian coordinates
  z = [6, 1, 1, 1, 1] # does not work, raises unspecific error, only ["C", "H", "H", "H", "H"] would work with version 1.1.1

  mb = get_molbar_from_coordinates(pos, z)
  ```
  would raise an unspecific molbar.exceptions.error.MolBarGenerationError: MolBarGenerationError, MolBar could not be generated for molecule. 
  This was quite a generic error message to be honest.
  
  This has been resolved by adding better error management and type annotations. Now, every input is checked if it is of valid type with assertions.

- Improved code quality by performing a comprehensive code cleanup and starting to increase the test suite coverage.
- Adopted the use of the Black linter for consistent code formatting.
- Enhanced numerical stability for the chirality index by improving the determination of asymmetry in molecules through symmetry operations recognition.
- Addressed potential issues with static linking of Fortran libraries to ensure users do not need to have these libraries installed.


## [1.1.1] - 2024-03-14

MolBar 1.1.1 is a maintenance release that fixes bugs discovered after the 1.1.0 release.

Main bug fixes:

- Includes a richer setup.py, since cp3.8 relies on setup.py for package information, as opposed to cp3.9 and newer, which prioritizes information from pyproject.toml.

## [1.1.0] - 2024-03-10
The MolBar v1.1.0 release adds Python 3.12.0 support, continuing from the v1.0.0 release. It's now easier to install with the standard Python way via PyPi with just "pip install molbar" due to its availability on PyPi.org (https://pypi.org/project/molbar/), i.e. without gitlab in between.
Here are the key updates:

### PyPi Upload and Build Wheels:

MolBar is on PyPi (pip install molbar), using build wheels for quicker installations by avoiding compilation of C or Fortran extensions when possible.

Wheels are a package format for Python: Designed to simplify the distribution and installation of Python software, they replace the traditional egg format.
Faster installation: Wheels allow for precompilation of code, eliminating the need for users to compile the software on their own machines. This results in significantly faster installation times compared to installing from source.
Consistency and compatibility: By including compiled binaries, wheels ensure that software runs consistently across environments and reduce the potential for errors associated with compilation on different system.

### Switch to Scikit-build:

With Python 3.12 dropping numpy.distutils, MolBar moved to the scikit-build/CMake to compile Fortran extensions, which supports more compilers and provides better cross-compilation and dependency management.

### More Input File Types:

MolBar now supports additional file types, including Gaussian (.gjf/.com), Turbomole, CIF, MOL, SDF, and XYZ.
The Python versions supported by this release are 3.8-3.12.
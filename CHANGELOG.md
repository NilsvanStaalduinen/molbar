# Changelog

## [1.2.0] - 2026-08-24

MolBar 1.2.0 is a major release that includes complete code refactoring, support for atropisomerism, extensive test coverage, and a new geometry-optimization toolkit.
This version introduces atropisomerism support while reducing the computational cost by half compared to the previous version. The codebase has been completely reorganized for improved maintainability and modularity, and a comprehensive test suite has been added to ensure robustness and stability.

### Atropisomerism Detection

Added automatic detection and idealization of atropisomeric structures through two independent classifiers:

- **Steric Classifier**: Physics-based model that predicts rotational barriers using Coulomb potential energy scans. The model analyzes steric repulsion between substituents during bond rotation to identify bonds with high energy barriers.

- **Electronic Classifier**: MPNN-based classifier that identifies bonds where electronic effects increase rotational barriers. The default classification threshold was tuned to 0.66 based on validation against the BACE and QMUGS datasets, favoring recall over precision so that true C=C/aromatic double bonds are not missed.

Both classifiers allow MolBar to describe two structures as conformers if the rotational barriers are below 20 kcal/mol.
However, if the rotational barrier exceeds 20 kcal/mol due to steric or electronic effects, the structures are described as distinct molecules.
MolBar describes the absolute configuration of atropisomers.

### Multiplicity 
The multiplicity is also now included in MolBar.
Be default, S0 is assumed, but the user can specify the multiplicity of the molecule (e.g., S0, T1, D0) to distinguish between different electronic states. This is particularly useful for applications in photochemistry and excited-state dynamics where the same molecular structure can exist in multiple electronic states with different properties.

### Code Refactoring

Complete reorganization of the codebase for improved maintainability and modularity:

- **New Module Structure**:
  - `molbar.molecule`: Introduced dedicated `Molecule` class to encapsulate atomic coordinates, elements, connectivity, bond orders, geometry classes, ring detection, and other molecular properties
  - `molbar.geometry`: Relocated geometry analysis functions (previously scattered across multiple modules) for VSEPR-based geometry classification and feature extraction
  - `molbar.topology`: Unified topology analysis including priorities, rings, and weighted bond order calculations
  - `molbar.constraints`: Separated constraint definitions for double bonds, allenes, rings, and general geometry into dedicated modules
  - `molbar.chirality`: Isolated chirality detection and chirality index calculation
  - `molbar.utils`: Consolidated utility functions including logger, vector operations, optimizer, and command-line tools

- **Removed Modules**: Eliminated `molbar.molgraph`, `molbar.indices`, `molbar.helper`, `molbar.io`, `molbar.fortranlib` in favor of the new structure

- **Improved Optimizer**: Implemented MolBar-specific optimizer with the `MolBarOpt` class. Supports both MolBar force field and custom energy functions with analytical derivatives.

### Testing

Added comprehensive test suite with 55 test files:

- Unit tests for all major components: topology, geometry, chirality, constraints, barcode calculation
- Integration tests for end-to-end workflows
- Dedicated atropisomerism tests with reference structures
- Regression tests for edge cases and numerical stability
- Tests for allene, double bond, ring, and geometry constraints
- Parser, printer, and utility function tests

### New Utilities

Added new command-line tools for molecular analysis:

- `moldiff`: Compare two molecular structures and identify differences (stereoisomerism, conformers, enantiomers, atropisomers)
- `molopt`: Geometry optimization using MolBar force field or custom functions
- `mbslice`: Extract specific layers from MolBar strings for analysis
- `fragcount`: Count molecular fragments in structures
- `schoenflies`: Determines a molecule's potential chirality and point group (Schoenflies symbol)

### Custom Force-Field Terms

`molopt` / `optimize_geometry` now accept `custom_bonds`, `custom_angles`, and `custom_dihedrals` to override or add target values on top of the derived MolBar force field (e.g. to drive a specific bond to a target length during optimization). A term whose atoms match a derived one replaces its target value; a term for atoms without an existing entry is added. Cannot be combined with a custom `energy_func`/`gradient_func`/`hessian_func`. The force constants for these terms are also configurable via `k_bonds`, `k_angles`, and `k_dihedrals` (previously hardcoded).

### xtb Wiberg Bond Order Input

The `molbar` CLI gained `-w`/`--wbo` to read bonding directly from a plain Wiberg bond order file as written by an xtb single point, instead of perceiving bonds from geometry or supplying a YAML constraint file. `--wbo-thrs` and `--wbo-electronic-thrs` control the connectivity and electronic-hindrance thresholds respectively. This is also available as `load_xtb_wbo_file` in the Python API, as an alternative to specifying `custom_wbo` in a YAML input file.

### Error Handling and Logging

Improved error handling with custom exception hierarchy:

- Introduced specific exceptions: `BarcodeError`, `InvalidInputError`, `CalculationError`, `MoleculeError`, `MolBarDifferenceError`
- Added structured logging system with configurable log levels, file output, and console control
- Input validation for all public API functions with clear error messages

### API Changes

- **Breaking Change**: Removed `molbar.idealize` module (geometry idealization is now integrated into the main workflow)
- **Additive Change**: New `return_data` parameter provides access to intermediate calculation data including priorities, geometry classes, constraint information, and topography details
- **Additive Change**: `get_molbar_from_coordinates` and related functions now support `debug` parameter for detailed logging
- **Additive Change**: Command-line interface supports new flags: `--debug`, `--log-file`, `--no-console`

### Performance Improvements

- Optimized connectivity matrix operations using NumPy broadcasting
- Replaced recursive graph traversal with breadth-first search using NumPy arrays
- Vectorized bond order and geometry calculations
- Reduced memory allocation in constraint generation

### Bug Fixes

- `get_molbars_from_files`/`get_molbars_from_coordinates`: A `multiplicities` list shorter than the number of molecules was silently truncated instead of raising an error, which could return fewer barcodes than molecules without any indication of why
- `moldiff`: Two structures with spectra of unequal length could be misreported as "Identical", since the spectrum diff only compared the common prefix; length is now checked before the identity verdict

### Build System

- Fixed source distribution to include CMakeLists.txt (resolves compilation failure when installing from tarball via pip)
- Updated MANIFEST.in to properly include all Fortran source files and CMake configuration
- Dropped Python 3.8 support (now requires Python 3.9+), matching what `cibuildwheel` 4.x can build

### Documentation

- Added comprehensive docstrings following NumPy style guide
- Included type hints for all public functions
- Added copyright headers with SPDX license identifiers to all modules

The Python versions supported by this release are 3.9-3.14.

## [1.1.2] - 2024-07-19

MolBar 1.1.2 is a maintenance release that fixes bugs discovered after the 1.1.1 release and focuses mainly on robustness and stability.

### API Change:
- **Breaking Change**: Moved `idealize_structure_from_file` and `idealize_structure_from_coordinates` from `molbar.barcode` to `molbar.idealize`.
- **Additive Change**: Instead of element symbols, atomic numbers can now be provided to the elements parameter in `get_molbar_from_coordinates` and `get_molbars_from_coordinates`. So ```z = [6, 1, 1, 1, 1] ``` instead of ```["C", "H", "H", "H", "H"]``` is also valid. See documentation for more details.
- **Additive Change**: The `molbar` package now includes three scripts that can be used as command-line tools. The latter two scripts are commonly used during the development of MolBar, which is why they have been included:
  1. `ensplit ensemble.xyz` - Splits an ensemble file into multiple files, each containing structures with the same unique MolBar.
  2. `princax coord.xyz` - Aligns the structure to its principal axes.
  3. `invstruc coord.xyz` - Mirrors the structure to yield the enantiomer.

### Main Changes:
- **Added Total Charge**: Introduced an additional charge layer to MolBar, which represents the total charge of the molecule and is located after the molecular formula. For example, methane cation is represented as `MolBar | 1.1.2 | CH3 | 1 | -121 20 20 381 | 60 | -55 12 12 332 | 0`, while methane anion is represented as `MolBar | 1.1.2 | CH3 | -1 | -121 20 20 381 | 60 | -55 12 12 332 | 0`. See documentation for more details.
- **Resolved Issue #152**: Enhanced error management and type annotations. All inputs are now validated for correctness.
- Ensure wheel compatibility across different platforms using `auditwheel` for Linux and `delocate` for macOS. This includes bundling the necessary Fortran libraries to ensure that all dependencies are included in the wheel. `auditwheel` repairs the wheels by including external shared libraries, copying these libraries into the wheel itself, and automatically modifying the appropriate RPATH entries so that these libraries will be picked up at runtime. Similarly, `delocate` performs these tasks for macOS, ensuring the wheel is self-contained and all dynamic libraries are correctly referenced.
- Added wheels for macOS 11.0+ for x86_64 architecture.
- Enhanced numerical stability for the chirality index by improving the determination of asymmetry in molecules through symmetry operations recognition.
- Improved code quality by performing a comprehensive code cleanup and starting to increase the test suite coverage.
- Adopted the use of the Black linter for consistent code formatting.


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
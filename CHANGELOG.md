## [1.1.0] - 2024-03-12
The MolBar v1.1.0 release adds  Python 3.12.0 support, continuing from the v1.0.0 version. It's now easier to install via PyPi with "pip install molbar" due to its availability on PyPi.org. Here are the key updates:


PyPi Upload and Build Wheels: MolBar is on PyPi, using build wheels for quicker installations by avoiding compilation of C or Fortran extensions when possible. However, Linux wheels are delayed until the next day. That's not a problem, since the installation process falls back to compiling from the source if the wheel for the OS and Python version is not available on PyPi.org:

Wheels are a package format for Python: Designed to simplify the distribution and installation of Python software, they replace the traditional egg format.
Faster installation: Wheels allow for precompilation of code, eliminating the need for users to compile the software on their own machines. This results in significantly faster installation times compared to installing from source.
Consistency and compatibility: By including compiled binaries, wheels ensure that software runs consistently across environments and reduce the potential for errors associated with compilation on different systems.



Switch to Scikit-build: With Python 3.12 dropping numpy.distutils, MolBar moved to the scikit-build system, which supports more compilers and provides better cross-compilation and dependency management.

More Input File Types: MolBar now supports additional file types, including Gaussian (.gjf/.com), Turbomole, CIF, MOL, SDF, and XYZ.

The Python versions supported by this release are 3.8-3.12.

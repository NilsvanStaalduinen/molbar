[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# MolBar

<div align="center">
<img src="logo.png" alt="logo" width="400" />
</div>

This package provides an implementation of the Molecular Barcode (MolBar) as a quantum chemistry-inspired molecular identifier to ensure data uniqueness in databases, supporting organic chemistry and inorganic molecules while attempting to describe relative and absolute configuration including centric, axial/helical and planar chirality.

It does this by performing a rigidity analysis to fragment a molecule into rigid parts idealized with a specific force field. The molecule is then described by different matrices encoding topology (connectivity), topography (3D positions of atoms after idealization), and absolute configuration (by calculating a chirality index). The barcode is the concatenated spectra of these matrices.

## Current Limitations 

Keep it mind that this is a work-in-progress alpha-version. 

So far, it should work well for organic and inorganic molecules with typical 2c2e bonding. It can describe molecules based on their relative and absolute configuration, including centric, axial/helical and planar chirality.

Problems can occur if the nature and stability of a bond is not easy to determine, especially for metal complexes with η-bonds. If you are not sure, just use the -d option (command line) or debug=True (Python module usage) to look at the optimized trajectories of each fragments. If something is unclear to you or something unusual happens, I would appreciate if you report it (by posting issues or by e-mail (van.staalduinen@pc.rwth-aachen.de)).

For rigidity analysis, MolBar only considers multiple bonds to be rigid. For example, an obstacle to rotation due to bulkiness of substituents is not taken into account, but can be added manually from the input file (additional dihedral constraint, but should be used as an exception).

So far, only .xyz and .coord files are supported. 

## Getting started (tested on Linux and macOS, compiling will probably not work on Windows)

Using a virtual environment is highly recommended because it allows you to create isolated environments with their own dependencies, without interfering with other Python projects or the system Python installation. This ensures that your Python environment remains consistent and reproducible across different machines and over time. To create one, type in the following command in your terminal:

```bash
 python3 -m venv path/to/venv
```
To activate the enviroment, type in (not needed for windows):
```bash
 source path/to/venv/bin/activate
```
After activation, you need two packages BEFORE installation, as it is needed for the installation process itself (compiling Fortran). The other dependencies are installed automatically.

```bash
pip install wheel
pip install numpy
```
Further, git needs to be installed. 
To install Molbar, enter the following command in your terminal:

```bash
pip install -e git+https://git.rwth-aachen.de/bannwarthlab/molbar.git#egg=molbar
```
## Commandline Usage

MolBar can be used as a command line tool.

The aminoacid L-alanine is given as .xyz-file format provided in 'molbar/example'.
To calculate the barcode for L-Alanine, simply enter

```text
molbar example/l_alanine.xyz

MolBar | 0.7.0 | C3NO2H7 | -307 -124 -91 -26 10 20 20 20 124 182 381 439 773 | -170 -16 75 90 252 518 | -154 -117 -67 -40 9 9 9 60 74 156 342 457 922 | -3 0 0 0 1 

```

MolBar is constructed as follows: 

```text
Version: 0.7.0
Molecular Formula: C3H7NO2 
Topology Spectrum: -307 -124 -91 -26 10 20 20 20 124 182 381 439 773 (Encoding atomic connectivity)
Heavy Atom Topology Spectrum: -170 -16 75 90 252 518 (Encoding atomic connectivity without hydrogen atoms. So if for two molecules, the topology spectra are different but the tautomer spectra are the same, both molecules are tautomeric structures)
Topography Spectrum : -154 -117 -67 -40 9 9 9 60 74 156 342 457 922 (3D arrangement of atoms in Cartesian space, also describes diastereomerism)
Absolute Configuration: -3 0 0 0 1 (Encoding absolute configuration for each fragment)
```

MolBar allows you to use some command line options:

```text
usage: molbar [-h] [-r] [-i INP [INP ...]] [-d] [-T THREADS] [-s] [-t] [-p] [-m {mb,topo,confacc,opt}] files [files ...]

positional arguments:
  files                 file(s)

options:
  -m {mb,topo,opt}, --mode {mb,topo,opt}
                      The mode to use for the calculations (either "mb" (default, calculates MolBar), "topo" (topology part only)
                      or "opt" (using stand-alone force field idealization, writes ".log" with trajectory and ".opt" with final structure))

  -i INP [INP ...], --inp INP [INP ...]
                        Path to input file to add further constraints. Example input can be found below.

  -d, --debug           Whether to print debugging information. 
                        Writes a "filename/" directory containing a json file with
                        important information that defines MolBar. Writes idealization trajectories of each fragment to same directory.

  -T THREADS, --threads THREADS
                        The number of threads to use for parallel processing of several files. MolBar generation for a single file is not parallelized. Usage as molbar *.xyz -T 8 -s

  -s, --save            Whether to save the result to a file of type "filename.mb"
  -t, --time            Print out timings.

  -p, --progress        Use a progress bar to illustrate the progress.

  -r, --remove          Detects duplicates and merge unqiue .mb files to one unique.csv. 
                        Duplicates are saved to duplicates.csv.
                        Parsed files need to be .mb files. Usage as 'molbar *.mb -r
```

Example for input file. Starts with $constraint, ends with $end. Should preferably be used only for stand-alone force field use (-m opt), since the barcode itself should be used more in a black box manner. However, it may be useful to constrain bonds with a additional dihedral (90°) for the barcode that are normally considered single bonds but whose rotation is hindered (e.g., binol systems with bulky substituents).

```text
$constraint
distance: 19,18, 1.50 #Atomic Index 1, Atomic Index 2, Bond length
angle: 19, 18, 14, 120.0 # Atomic Index 1, Atomic Index 2, Atomic Index 3, angle in degrees 
dihedral: 19,18,14,13, 90.0 # Atomic Index 1, Atomic Index 2, Atomic Index 3, Atomic Index 4, dihedral in degrees 
$end
```
NOTE:
If you need to process several molecules at once, it is recommended to pass all molecules to the code at once (e.g. with *.xyz) while specifying the number of threads the code should use:
```bash
molbar *.xyz -T N_threads -s
```
The latter option (-s) is used to store the barcode to .mb files. 

## Python Module Usage

MolBar can also be used as a Python module. 

```python
  from molbar.molbar import get_molbar
  import os

  path = "path/to/dir"

  files = [os.path.join(path, file) for file in os.listdir(path) if (file.endswith(".xyz"))] 

  get_molbar(files, threads=8, save=True)
```

Arguments:
```text
files (list(str)): A list of input file paths to be processed (either .xyz or .coord files).
```
```text
mode (str): The mode to use for the calculations (either "mb" (default, calculates MolBar), "topo" (topology part only) or "opt" (using stand-aloneforce field idealization, writes ".log" with trajectory and ".opt" with final structure))
```
```text
threads (int): The number of threads to use for parallel processing of several files. MolBar generation fo a single file is not parallelized. 
```
```text       
save (bool): Whether to save the result to a file of type "filename.mb"
```
```text
debug (bool): Whether to print debugging information. Writes a "filename/" directory containing a json file with important information that defines MolBar. Writes idealization trajectories of each fragment to same directory. 
```
```text
timing (bool): Whether to print the duration of the calculation (to stdout).
```
```text
NOT WORKING RIGHT NOW.
constraints (list(dict)): A list of dictionaries containing the constraints for the calculations. Should be used mainly for stand-alone force field optimization and only in exceptional cases for MolBar. Atom index counting starts at 1. Angles and dihedrals are given in degrees.
Example:

constraints = [constraint_file1, constraint_file2, ...]

constraint_file1 = [{
    "bonds": [[atom_index1, atom_index2]...],
    "ideal_bonds": [bond_length,...],
    "angles": [[atom_index1, atom_index2, atom_index3]...],
    "ideal_angles": [angle,...],
    "dihedrals": [[atom_index1, atom_index2, atom_index3, atom_index4]...],
    "ideal_dihedrals": [dihedral,...] }]
 ```
```text                                    
progress (bool): Whether to display a progress bar during processing.
```
```text      
Returns:
    Returns a 2-by-n array where the first row contains the input file paths and the second row contains the
    molecular barcodes as strings.
```

## Acknowledgements

MolBar relies on the following libraries
and packages:

*   [networkx](https://networkx.org/)
*   [NumPy](https://numpy.org)
*   [SciPy](https://scipy.org)
*   [tqdm](https://github.com/tqdm/tqdm)
*   [joblib](https://joblib.readthedocs.io/en/latest/)

Thank you!

## License and Disclaimer

MIT License

Copyright (c) 2022 Nils van Staalduinen, Christoph Bannwarth

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

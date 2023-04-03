[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# MolBar

<div align="center">
<img src="logo.png" alt="logo" width="400" />
</div>


This package provides an implementation of the Molecular Barcode (MolBar) as quantum chemistry-inspired molecular identifier to ensure data uniqueness in databases, supporting organic chemistry and inorganic molecules describing relative and absolute configuration including centric, axial/helical and planar chirality.

## Current Limitations 

So far, it should work well for organic and inorganic molecules with normal 2c2e bonding. It can describe molecules based on their relative and absolute configuration, including centric, axial/helical and planar chirality.

Problems can occur if the bond is not easy to determine, especially for metal complexes with η-bonds. If you are not sure, just use the -d option (command line) or debug=True (Python package) to look at the optimized trajectories. If something is unclear to you or something unusual happens, I would appreciate if you report it (by posting issues or by e-mail (van.staalduinen@pc.rwth-aachen.de)).

The calculation of the bond orders is not yet fully finalized, limitations can occur for example for supramolecular molecules with many double bonds. This needs some work. 

So far, only .xyz and .coord files are supported. 

## First time setup
At the moment, this package is not hosted on PyPi, so you will need to do a local installation on your system if you want to use it in other scripts you use. First, clone this repo to your local system.
Using a virtual environment is highly recommended because it allows you to create isolated environments with their own dependencies, without interfering with other Python projects or the system Python installation. This ensures that your Python environment remains consistent and reproducible across different machines and over time. To create one, type in the following command in your terminal:

```bash
 python3 -m venv path/to/venv
```
To activate the enviroment, type in this command
```bash
 source path/to/venv/bin/activate
```

 After you have cloned the repository, make sure to run setup.py so you can install any dependencies and the MolBar package. To run the setup.py file, type in the following command in your terminal:

```bash
pip install .
```
### Commandline Usage

Molbar can be used as a commandline tool.

The aminoacid L-alanine is given as .xyz-file format provided in 'molbar/example'.
For calculating the barcode for L-alanine, simply type

```bash
molbar example/l_alanine.xyz

MolBar | 0.5.0 | C3H7NO2 | -307 -124 -91 -26 10 20 20 20 124 182 381 439 773 | -170 -16 75 90 252 518 | -824 -4 441 657 2838 | -3 0 0 0 1  

```

MolBar is constructed as follows: 

```bash
Version: 0.5.0
Molecular Formula: C3H7NO2 
Topology Spectrum: -307 -124 -91 -26 10 20 20 20 124 182 381 439 773 (Encoding atomic connectivity)
Tautomer Spectrum: -170 -16 75 90 252 518 (Encoding atomic onnectivity without hydrogen atoms. So if for two molecules, the topology spectra are different but the tautomer spectra are the same, both molecules are tautomeric structures)
Relative Configuration: -824 -4 441 657 2838 (Encoding relative configuration for each fragment)
Absolute Configuration: -3 0 0 0 1 (Encoding absolute configuration for each fragment)
```

MolBar allows you to use some commandline options:

```bash
positional arguments:
  files                 file(s)

options:
  -h, --help            show this help message and exit
  -r, --remove          Detects duplicates and merge unqiue .mb files to one unique.csv. Duplicates are saved to duplicates.csv. Parsed files need to be .mb files. Usage as 'molbar *.mb -r
  -i CONTROL, --inp CONTROL Path to input file to add further constraints. Example file is given below. (Not fully tested, but I hope it works fine)
  -d, --debug           Increase output verbosity for debugging. Creates directory 'filename/' containing opt trajectories of fragments as well as debug.json containing all necessary information about what the code calculated.
  -T THREADS, --threads THREADS
                        Set number of threads. Useful if several files are parsed at once. Usage as 'molbar *.xyz -T n_threads
  -s, --save            Saving identifier(s) to files (.mb, .smi, .inc)
  -t, --time            Print out timings.
  -p, --progress        Use a progress bar to illustrate the progress.
  -m {mb,topo, opt}, --mode {mb,topo,opt}
                        Select the calculation mode: either 'mb' (MolBar), 'topo' (topology only) or 'opt' (idealise whole molecule with force field). Defaults to '-m mb'.
```

Example for input file. Starts with $constraint, ends with $end. Should preferably be used only for force field use (-m opt), since the barcode itself should be used more as a black box. However, it may be useful to constrain bonds for the barcode that are normally considered single bonds but whose rotation is hindered (e.g., binol systems with bulky substituents).

```bash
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
The latter option is used to store the identifers to .mb files. 

## Python Module Usage

(Not working right now, due to memory leak).

MolBar can also be used as a Python module with:

```bash
import molbar

molbar.calculation.calculate(file=["path/to/file1.xyz","path/to/file2.xyz"])
```
```bash
  Args:
      files (list): A list of input file paths to be processed.
      debug (bool): Whether to print debugging information.
      threads (int): The number of threads to use for parallel processing.
      save (bool): Whether to save the result to a file. (.mb file)
      timing (bool): Whether to print the duration of the calculation.
      all_constraints (list): A list of dictionaries containing the constraints for the calculations. 
      With  [{"bonds": [19,18], "ideal_bonds": [1.50], "angles": [19,18,14], "ideal_angles": [120.0], "dihedrals": [19,18,14,13], "ideal_dihedrals": [90.0]}, # Constraint for the first file
             {....}] # Constraint for the first file
      progress (bool): Whether to display a progress bar during processing.
      mode (str): The mode to use for the calculations. Select the calculation mode: either 'mb' (MolBar), 'topo' (topology only) or 'opt' (idealise whole molecule with force field). Defaults to '-m mb'.  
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
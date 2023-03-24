[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# MolBar

<div align="center">
<img src="logo.png" alt="logo" width="400" />
</div>


This package provides an implementation of the Molecular Barcode (MolBar) as a biunique, quantum chemistry-inspired molecular identifier to ensure data uniqueness in databases, supporting organic chemistry and inorganic chemistry. 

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

MolBar | 0.3.4 | -339 -140 -110 -32 13 20 20 20 160 237 432 528 850 | -209 -8 130 160 354 633 | -2 0 2 4 9 | -3 0 0 0 0

```

MolBar allows you to use some commandline options:

```bash
positional arguments:
  files                 file(s)

options:
  -h, --help            show this help message and exit
  -r, --remove          Detects duplicates and merge unqiue .mb files to one unique.csv. Duplicates are saved to duplicates.csv. Parsed files need to be .mb files. Usage as 'molbar *.mb -r
  -c CONTROL, --control CONTROL
                        Path to control file to add further dihedral constraints.
  -d, --debug           Increase output verbosity for debugging. Creates directory 'filename/' containing opt trajectories of fragments as well as debug.json containing all necessary information about what the code calculated.
  -T THREADS, --threads THREADS
                        Set number of threads. Useful if several files are parsed at once. Usage as 'molbar *.xyz -T n_threads
  -s, --save            Saving identifier(s) to files (.mb, .smi, .inc)
  -t, --time            Print out timings.
  -p, --progress        Use a progress bar to illustrate the progress.
  -m {mb,topo,all,confacc}, --mode {mb,topo,all,confacc}
                        Select the calculation mode: either 'mb' (MolBar), 'topo' (topology only), 'opt' (idealise whole molecule with force field) 'all' (all identifiers MolBar, SMILES and InChI) 'confacc' (graph, ring and priorities only). Defaults to '-m mb'.
```

NOTE:
If you need to process several molecules at once, it is recommended to pass all molecules to the code at once (e.g. with *.xyz) while specifying the number of threads the code should use:
```bash
molbar *.xyz -T N_threads

MolBar | 0.3.4 | -339 -140 -110 -32 13 20 20 20 160 237 432 528 850 | -209 -8 130 160 354 633 | -2 0 2 4 9 | -3 0 0 0 0

```

## Python Module Usage

MolBar can also be used as a Python module with:

```bash
import molbar

molbar.calculation.calculate(file=["path/to/file1.xyz","path/to/file2.xyz"])
```
```
Args:
        files (list): list of file paths. 
        debug (bool, optional): Increase output verbosity for debugging. Creates directory 'filename/' containing opt trajectories of fragments as well as
                        debug.json containing all necessary information about what the code calculated.
        threads (int, optional): number of threads (if several .xyz should be handled in parallel). Defaults to 1.
        save (bool, optional): Saving identifier(s) to files (.mb, .smi, .inc). Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
        progress (bool, optional): Use a progress bar to illustrate the progress.
        mode (str): Select the calculation mode: either 'mb' (MolBar), 'topo' (topology only), 'opt' (idealise whole molecule with force field) 'all' (all identifiers MolBar, SMILES and InChI) 'confacc' (graph, ring and priorities only). Defaults to '-m mb'.
```
## Acknowledgements

MolBar relies on the following libraries
and packages:

*   [ASE](https://wiki.fysik.dtu.dk/ase/ase/atoms.html)
*   [DScribe](https://singroup.github.io/dscribe/latest/)
*   [networkx](https://networkx.org/)
*   [NumPy](https://numpy.org)
*   [SciPy](https://scipy.org)
*   [tqdm](https://github.com/tqdm/tqdm)

For determining SMILES and InChI:

*   [RDKit](https://github.com/rdkit/rdkit)

Thank you!

## License and Disclaimer

MIT License

Copyright (c) 2022 Nils van Staalduinen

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
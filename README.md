
# MolBar

<p align="center">
  <img src="logo.png" alt="logo" width="400" />
</p>

This package provides an implementation of the Molecular Barcode (MolBar) as a biunique, physics-inspired molecular representation as it based on the spectrum of a Hückel-motivated adjacency matrix.

## First time setup
At the moment, the library is not hosted on PyPi, so you will need to do a local installation on your system if you want to use it in other scripts you use. First, clone this repo to your local system. After you have cloned the repository, make sure to run setup.py so you can install any dependencies you may need. To run the setup.py file, type in the following command in your terminal. This compiles also Fortran-written extension automatically.

```bash
pip install .
```

The use of a virtual environment is strongly recommended. 

NOTE: One dependency relies on 'Numba', which is not yet compatible with Python 3.11, so MolBar requires Python < 3.11 at the moment. To set up a virtual environment with a different Python version than your global environment, you can use the Python package 'virtualenv'. For example, if you want to use a virtual environment with Python 3.10 (if the corresponding executable is located somewhere on your device), run the following command:

```bash
 virtualenv --python="/path/to/python3.10" "path/to/virtual/enviroment"
```


### Commandline Usage

Molbar can be used as commandline tool by: 

The aminoacid L-alanine is given as .xyz-file format.
For calculating the barcode for L-alanine, simply type

```bash
molbar example/l_alanine.xyz

MolBar | 0.0.2 | -339 -140 -110 -32 13 20 20 20 160 237 432 528 850 | -209 -8 130 160 354 633 | -4 0 0 2 | -11 -4 3 42

```
positional arguments:
  files                 .xyz-file(s)
```
optional arguments:
  -h, --help            show this help message and exit
  -d, --debug           Increase output verbosity for debugging
  -T THREADS, --threads THREADS
                        Set number of threads, which is useful when multiple files are passed simultaneously. 
                        MolBar is then generated for the molecules in parallel. Note: -omb is highly recommended in this case to store MolBar for each molecule in one file.
  -omb, --omb           saving MolBar to .mb file.
  -t, --time            print out timings.
  -p, --progress        use a progress bar to illustrate the progress.
```
## Python Module Usage

MolBar can also be used as a Python module with:

```bash
import molbar

molbar.barcode.calculate(file=["path/to/file1.xyz","path/to/file2.xyz"])
```
```
Args:
        files (list): list of file paths. 
        debug (bool, optional): if debug file should be generated. Defaults to False.
        threads (int, optional): number of threads (if several .xyz should be handled in parallel). Defaults to 1.
        omb (bool, optional): if MolBar should be stored in .mb-file. Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
        progress (bool, optional): use a progress bar to illustrate the progress.
```
## Acknowledgements

References to the following separate libraries
and packages:

*   [ASE](https://wiki.fysik.dtu.dk/ase/ase/atoms.html)
*   [DScribe](https://singroup.github.io/dscribe/latest/)
*   [networkx](https://networkx.org/)
*   [NumPy](https://numpy.org)
*   [SciPy](https://scipy.org)
*   [tqdm](https://github.com/tqdm/tqdm)

Thank you!

## License and Disclaimer

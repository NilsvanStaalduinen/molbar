![header](imgs/header.jpg)

# MolecularBarcode

This package provides an implementation of a molecular barcode as a molecular repesentation and as an unique identifier for given molecule in cartesian coordinates.

## First time setup

1. Optional, but recommened: 
    You may want to create a [Python Virtual Environment](https://docs.python.org/3/tutorial/venv.html)
    to prevent conflicts with your system's Python environment.

    Create Python Virtual Environment (for example in package directory)
    ```bash
    python3 -m venv venv
    ```
    ```bash
    source venv/bin/activate
    ```
    Now your you are using the Python Virtual Environment.
    
    To deactivate Python Virtual Environment and use your system's Python enviroment again.

    ```bash
    deactivate
    ```
 
1.  Install the `MolecularBarcode` dependencies.

    ```bash
    pip3 install -r requirements.txt
    ```

1.  Edit .bashrc in your home directory and add the following two lines:

    ```bash
    export PATH="/path/to/dir/molbar/bin:$PATH"
    export PYTHONPATH="/path/to/dir/molbar/src:$PYTHONPATH"
    ```
    To source your .bashrc, simply type

    ```bash
    source ~/.bashrc
    ```
1. If using a virtual enviroment, add those lines also to the activate file in /path/to/venv/bin/
   
   ```bash
    export PATH="/path/to/dir/molbar/bin:$PATH"
    export PYTHONPATH="/path/to/dir/molbar/src:$PYTHONPATH"
    ```



### Commandline Usage

Below are two examples on how to use the MolecularBarcode.

The aminoacid L-alanine is given as cartesian coordinates in the file coord.xyz.
For calculating the barcode for L-alanine, simply type

```bash
molbar coord.xyz 
```
The barcode is streamed to the stdout.

```bash
-34 -14 -11 -3 1 2 2 2 16 24 43 53 85 | 1 |  |
```

### Usage as python module

To get calculate the MolecularBarcode in an python script, for example:

```bash
from molbar import Barcode

#Returns MolecularBarcode as a str
Barcode(path/to/file).barcode

#Returns part of barcode as a np.array, either one of: connectivity, stereocenter, cistrans_double_bond, cistrans_ring

Barcode(path/to/file).dummy_part_of_barcode

```

## Acknowledgements

References to the following separate libraries
and packages:

*   [ASE](https://wiki.fysik.dtu.dk/ase/ase/atoms.html)
*   [DScribe](https://singroup.github.io/dscribe/latest/)
*   [matplotlib](https://matplotlib.org/)
*   [NumPy](https://numpy.org)
*   [pandas](https://pandas.pydata.org/)
*   [SciPy](https://scipy.org)
*   [tqdm](https://github.com/tqdm/tqdm)

Thank you!

## License and Disclaimer

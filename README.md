
# MolecularBarcode

This package provides an implementation of a molecular barcode as a molecular repesentation and as an unique identifier for given molecule in cartesian coordinates.

## First time setup

1.  Optional, but recommended:
    You may want to create a [Python Virtual Environment](https://docs.python.org/3/tutorial/venv.html)
    to prevent conflicts with your system's Python environment.

    Create Python Virtual Environment in molbar diectory.
    ```bash
    python3 -m venv /path/to/dir/molbar/venv
    ```
    To activate the Python Virtual Environment, type
    ```bash
    source /path/to/dir/molbar/venv/bin/activate
    ```
    Now your you are using the Python Virtual Environment.

 
1.  Install the `MolecularBarcode` dependencies.

    ```bash
    pip3 install -r requirements.txt
    ```

1.  Edit .bashrc/.zshrc in your home directory and add the following lines:

    ```bash
    export PATH="/path/to/dir/molbar/molbar:$PATH"
    export PYTHONPATH="/path/to/dir/molbar/molbar:$PYTHONPATH"
    ```

    For sourcing, type

    ```bash
    source ~/.bashrc
    ```

    or
    
    ```bash
    source ~/.zshrc
    ```
1.  For your virtual enviroment, add those lines also to the /path/to/venv/bin/activate file
   
    ```bash
    export PATH="/path/to/dir/molbar/molbar:$PATH"
    export PYTHONPATH="/path/to/dir/molbar/molbar:$PYTHONPATH"
    ```

1.  To deactivate Python Virtual Environment and use your system's Python enviroment again.

    ```bash
    deactivate
    ```

### Commandline Usage

Below are two examples on how to use the MolecularBarcode.

The aminoacid L-alanine is given as cartesian coordinates in the file coord.xyz.
For calculating the barcode for L-alanine, simply type

```bash
molbar coord.xyz 
```

molbar is a bash script (located in /path/to/dir/molbar/bin) automatically activating your Python Virtual Environment 
and then running the molbar.py script.

The barcode is streamed to the stdout.

```bash
-34 -14 -11 -3 1 2 2 2 16 24 43 53 85 | 1 |  |
```

### Usage as python module

To calculate the barcode in any python script:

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

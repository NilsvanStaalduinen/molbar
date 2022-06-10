
# MolBar

This package provides an implementation of a MolBar as a biunique molecular representation based on the spectrum of Hückel-motivated adjacency matrix.

## First time setup

1.  You may want to create a [Python Virtual Environment](https://docs.python.org/3/tutorial/venv.html)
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
    You might need to update the shebang line in the molbar/molbar file. 

 
1.  Install the `MolBar` dependencies.

    ```bash
    pip3 install -r requirements.txt
    ```

1.  Edit .bashrc/.zshrc in your home directory and add the following lines (Don't forget to source afterwards):

    ```bash
    export PATH="/path/to/dir/molbar:$PATH"
    ```
1.  For your virtual enviroment, add those lines also to the /path/to/venv/bin/activate file
   
    ```bash
    export PATH="/path/to/dir/molbar:$PATH"
    export PYTHONPATH="/path/to/dir/molbar/barcode:$PYTHONPATH"
    ```

1.  To deactivate the virtual enviroment and use your system's Python enviroment again.

    ```bash
    deactivate
    ```

### Commandline Usage

Below is one example on how to use the MolBar.

The aminoacid L-alanine is given as .xyz-file format.
For calculating the barcode for L-alanine, simply type

```bash
molbar coord.xyz 
```

MolBar uses a bash script (located in /path/to/dir/molbar/bin) automatically activating your virtual enviroment 
and then running the barcode.py script within the virtual enviroment.

The barcode is streamed to the stdout.

```bash
-34 -14 -11 -3 1 2 2 2 16 24 43 53 85 | 1 |  |
```


## Acknowledgements

References to the following separate libraries
and packages:

*   [ASE](https://wiki.fysik.dtu.dk/ase/ase/atoms.html)
*   [DScribe](https://singroup.github.io/dscribe/latest/)
*   [matplotlib](https://matplotlib.org/)
*   [networkx](https://networkx.org/)
*   [NumPy](https://numpy.org)
*   [pandas](https://pandas.pydata.org/)
*   [SciPy](https://scipy.org)
*   [tqdm](https://github.com/tqdm/tqdm)

Thank you!

## License and Disclaimer

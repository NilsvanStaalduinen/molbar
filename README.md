
# MolBar

This package provides an implementation of a MolBar as a biunique molecular representation based on the spectrum of a Hückel-motivated adjacency matrix.

## First time setup
1.  xTB must be installed on your machine. Please visit [this website](https://xtb-docs.readthedocs.io/en/latest/setup.html) for instructions.
1.  You may want to create a [Python Virtual Environment](https://docs.python.org/3/tutorial/venv.html)
    to prevent conflicts with your system's Python environment.

    Create Python Virtual Environment in molbar diectory.
    ```bash
    python3 -m venv venv_molbar
    ```
    Edit venv_molbar/bin/activate and add the following line:

    ```bash
    export PYTHONPATH="/path/to/dir/molbar/:$PYTHONPATH"
    ```
    To activate the Python Virtual Environment, type
    ```
    source venv_molbar/bin/activate
    ```
    Now your you are using the Python Virtual Environment.
    Important: You  need to update the shebang in the molbar file. 
    ```bash
    #!/path/to/dir/molbar/venv_molbar/bin/python
    ```
 
1.  Install the `MolBar` dependencies.

    ```bash
    pip3 install -r requirements.txt
    ```
1.  Edit .bashrc/.zshrc in your home directory and add the following lines (Don't forget to source afterwards):

    ```bash
    export PATH="/path/to/dir/molbar/molbar:$PATH"
    ```

1.  To deactivate the virtual enviroment and use your system's Python enviroment again.

    ```bash
    deactivate
    ```
1. To check wether molbar was installed succesfully, run the following command in the molbar directory. 

    ```bash
    pytest
    ```
### Commandline Usage

Below is one example on how to use the MolBar.

The aminoacid L-alanine is given as .xyz-file format.
For calculating the barcode for L-alanine, simply type

```bash
molbar coord.xyz

-34 -14 -11 -3 1 2 2 2 16 24 43 53 85 | 1 |  |

```
positional arguments:
  files                 .xyz-file(s)

optional arguments:
  -h, --help            show this help message and exit
  -d, --debug           Increase output verbosity for debugging
  -T THREADS, --threads THREADS
                        set number of threads
  -omb, --omb           saving MolBar to .mb file
  -t, --time            print out timings.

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
*   [xTB](https://xtb-docs.readthedocs.io/)

Thank you!

## License and Disclaimer

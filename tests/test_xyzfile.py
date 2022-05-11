import os
from molbar.molecules.xyzfile import XYZ
import numpy as np

def test_do_nothing():
    pass

def test_read_file():

    file = os.path.join(os.getcwd(),"tests/test_molecules/h2.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    assert n_atoms == 2, f"Read number of atoms in {file} is wrong."

    np.testing.assert_array_equal(coordinates, [[0,0,0],[0,0,0.74100]], f"Read cart. coordinates in {file} are wrong.")

    np.testing.assert_array_equal(atoms, ["H", "H"], f"Read atoms in {file} are wrong.")

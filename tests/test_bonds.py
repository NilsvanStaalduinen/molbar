import os
import numpy as np
from molbar.molecules.xyzfile import XYZ
from molbar.molecules.bonds import Bonds

def test_do_nothing():
    pass


def test_bond_detection():

    file = os.path.join(os.getcwd(),"tests/molecules/remdesivir.xyz")

    n_atoms, _, atoms = XYZ(file).read_file()

    Bonding = Bonds(file, n_atoms, atoms)
    
    double_bond = [[0, 6], [8, 32], [10, 27], [19, 22], [22, 24], [23, 24], [34, 37], [34, 38], [37, 39], [38, 40], [39, 41], [40, 41]]

    triple_bond = [[12,21]]

    np.testing.assert_array_equal(double_bond, Bonding.double_bonds, f"Incorrect determination of the double bonds")

    np.testing.assert_array_equal(triple_bond, Bonding.triple_bonds, f"Incorrect determination of the triple bonds")

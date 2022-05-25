import os
from molbar.molecules.xyzfile import XYZ
from molbar.molecules.bonds import Bonds
import numpy as np

from molbar.molecules.molecule import Molecule
from molbar.molecules.xyzfile import XYZ
import os
import numpy as np

def test_do_nothing():
    pass

def test_average_bond_order():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(coordinates, atoms, n_atoms)

    bonds = Bonds(n_atoms, atoms, Mol.graph, Mol.summed_coordination_number)
    
    bo = [1, 2, 2, 1, 1, 1.5, 1.5, 1, 1, 1, 1, 1.33, 1.33, 1.33, 1.33,1.33,1.33,1,1,1,1,1,1,1,1,1,1]

    np.testing.assert_array_equal(bo, bonds.bond_order, "Calulated average bond orders are wrong.")

def test_double_bonds():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(coordinates, atoms, n_atoms)

    bonds = Bonds(n_atoms, atoms, Mol.graph, Mol.summed_coordination_number)
    
    double_bond = [[5,11], [6,14], [6, 16], [12, 13], [12,14], [13,15], [15,16]]

    np.testing.assert_array_equal(double_bond, bonds.double_bonds, "Calulated average bond orders are wrong.")

        
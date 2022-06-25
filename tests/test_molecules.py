from molbar.molecules.molecule import Molecule
from molbar.molecules.xyzfile import XYZ
import os
import numpy as np

def test_do_nothing():
    pass

def test_atom_in_ring():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(file, coordinates, atoms, n_atoms)

    for i in range(n_atoms):

        if i in [0,1,2, 5, 7, 10, 17,18, 19, 20, 21, 22, 23, 24, 25, 26]:

            assert Mol.atom_in_ring(i) == False, f"{i} i of imidacloprid.xyz is incorrectly recognised as part of a ring."

        else: 
            assert Mol.atom_in_ring(i) == True, f"{i} of imidacloprid.xyz is incorrectly not recognised as part of a ring."


def test_atom_in_specific_ring():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(file, coordinates, atoms, n_atoms)

    assert Mol.atom_in_specific_ring(8, [3, 11, 4, 9, 8]) == True, f"{8} of imidacloprid.xyz is incorrectly not recognised as part of the same ring as [3, 11, 4, 9, 8]."
    
    assert Mol.atom_in_specific_ring(8, [6, 16, 15, 13, 12, 14]) == False, f"{8} of imidacloprid.xyz is incorrectly recognised as part of the same ring as [6, 16, 15, 13, 12, 14]."
    

def test_detect_geometry():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(file, coordinates, atoms, n_atoms)

    classes = ['linear_cn1', 'linear_cn1', 'linear_cn1', 'trigonal_planar', 'trigonal_planar', 'bent', 'bent', 'trigonal_planar', 'tetrahedral', 'tetrahedral', 'tetrahedral', 'trigonal_planar', 'trigonal_planar', 'trigonal_planar', 'trigonal_planar', 'trigonal_planar', 'trigonal_planar', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1', 'linear_cn1']
    
    np.testing.assert_array_equal(Mol.geometry_classes, classes, "Geometry classes are incorrectly recognised.")

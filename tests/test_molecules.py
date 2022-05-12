from sklearn.datasets import make_multilabel_classification
from molbar.molecules.molecule import Molecule
from molbar.molecules.xyzfile import XYZ
import os
import numpy as np

def test_do_nothing():
    pass

def test_as_graph():

    file = os.path.join(os.getcwd(),"tests/molecules/chirality/r_alanine.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    graph = Molecule(coordinates, atoms, n_atoms).as_graph()

    np.testing.assert_array_equal(np.sort(graph[3]), [2,4,5,6], f"Change in coordination number matrix in {file}.")


  
import os
from molbar.molecules.xyzfile import XYZ
from molbar.molecules.molecular_graph import MolecularGraph
from molbar.molecules.molecule import Molecule


def test_do_nothing():
    pass

def test_atom_in_ring():

    file = os.path.join(os.getcwd(),"tests/molecules/imidacloprid.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol = Molecule(coordinates, atoms, n_atoms)

    Graph = MolecularGraph(Mol.cn_matrix)

    rings = Graph.detect_rings()

    assert len(rings) == 2, " Rings are incorrectly identified."

    file = os.path.join(os.getcwd(),"tests/molecules/chirality/troeger.xyz")

    n_atoms, coordinates, atoms = XYZ(file).read_file()

    Mol2 = Molecule(coordinates, atoms, n_atoms)

    Graph2 = MolecularGraph(Mol2.cn_matrix)

    rings2 = Graph2.detect_rings()

    assert len(rings2) == 1, " Ring is incorrectly identified."
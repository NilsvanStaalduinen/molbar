#!/usr/bin/env python3

import numpy as np
from barcodes.connectivity_barcode import Connectivity
from barcodes.chirality_barcode import Chirality_Barcode
from barcodes.double_bond_barcode import DB_Barcode
from molecules.molecule import Molecule
from molecules.xyz_file import XYZ
import sys
from itertools import count
from multiprocessing import Process


class Barcode:
    """
    Class to generate MolBar for a given molecule.

    Args:
        _path_to_file (str): path to .xyz file. Defaults to "coord.xyz"
        molecule (Molecule): molecule as Molecule object to calculate barcode for.
        connectivity (list): connectivity barcode
        stereocenter (list): stereocenter barcode
        cistrans_ring (list): cis/trans barcode for rings
        cistrans_double_bond (list): cis/trans barcode for double bonds
        barcode (list): concatenated barcodes
    """

    def __init__(self, path="coord.xyz", geometry=None, elements=None) -> None:
        """
        Constructs all the necassary attributes for the Barcode object.
        Either path to .xyz file or geometry and elements as np.ndarray must be given.

        Args:
            path (str, optional): path to .xyz file. Defaults to "coord.xyz".
            geometry (np.ndarray, optional): cartesian coordinates of molecule. Defaults to None.
            elements (np.ndarray, optional): elements of atoms in molecule . Defaults to None.
        """

        self._path_to_file = path

        if isinstance(geometry, np.ndarray) == False and isinstance(elements, np.ndarray) == False:

            n_atoms, geometry, elements = XYZ(self._path_to_file).read_file()

        else:

            n_atoms = len(elements)

        self.molecule = Molecule(
            geometry, elements, n_atoms, Ring=True, Double_Bond=True)

        self.connectivity = Connectivity(self.molecule).calculate_barcode()

        chirality = Chirality_Barcode(self.molecule)

        self.stereocenter = chirality.stereocenter_barcode

        self.cistrans_ring = chirality.cistrans_ring_barcode

        self.cistrans_double_bond = DB_Barcode(
            self.molecule).cistrans_double_bond_barcode

        self.barcode = " ".join([str(x) for x in self.connectivity]) + " | " + " ".join([str(x) for x in self.stereocenter]) + \
            " | " + " ".join([str(x) for x in self.cistrans_ring]) + \
            " | " + " ".join([str(x) for x in self.cistrans_double_bond])


def print_barcode():
    """
    Prints the total MolBar representation.

    Args:
        None
    
    Returns:
        None

    """
    print(Barcode(sys.argv[1]).barcode)


if __name__ == '__main__':

    counter = count(0)

    p1 = Process(target=print_barcode, name='Barcode')

    p1.start()

    p1.join(timeout=60)

    p1.terminate()

    if p1.exitcode is None:

        print(f'TimeOut: MolBar Generation has exceeded 60 sec.')

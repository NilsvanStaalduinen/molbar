#!/usr/bin/env python3

import numpy as np
import os
from barcodes.connectivity_barcode import Connectivity
from barcodes.chirality_barcode import Chirality_Barcode
from barcodes.double_bond_barcode import DB_Barcode
from molecules.molecule import Molecule
from molecules.xyz_file import XYZ
import timeit
import sys
import time
from itertools import count
from multiprocessing import Process

class Barcode:
    """
    Class to calculate the barcode of a given molecule.

    Args:
        _path_to_file (str): path to .xyz file. Defaults to "coord.xyz"
        molecule (Molecule): molecule as Molecule object to calculate barcode for.
        connectivity (list): connectivity barcode
        stereocenter (list): stereocenter barcode
        cistrans_ring (list): cis/trans barcode for rings
        cistrans_double_bond (list): cis/trans barcode for double bonds
        barcode (list): concatenated barcodes
    """
    def __init__(self, path="coord.xyz", geometry = None, elements = None) -> None:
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

        starttime = timeit.default_timer()
            
        self.molecule = Molecule(geometry, elements, n_atoms, Detect_Rings_and_Double_Bonds=True)

        #print("Calculating molecule properties takes:", timeit.default_timer() - starttime)

        self.connectivity = Connectivity(self.molecule).calculate_barcode()

        chirality = Chirality_Barcode(self.molecule)

        self.stereocenter = chirality.stereocenter_barcode

        self.cistrans_ring = chirality.cistrans_ring_barcode

        self.cistrans_double_bond = DB_Barcode(self.molecule).cistrans_double_bond_barcode
        #self.cistrans_double_bond = []

        self.barcode = " ".join([str(x) for x in self.connectivity]) + " | " + " ".join([str(x) for x in self.stereocenter]) + " | " + " ".join([str(x) for x in self.cistrans_ring]) + " | " + " ".join([str(x) for x in self.cistrans_double_bond])


def print_barcode():
    print(Barcode(sys.argv[1]).barcode)

if __name__ == '__main__':

    # counter is an infinite iterator
    counter = count(0)
    p1 = Process(target=print_barcode, name='Barcode')
    p1.start()
    p1.join(timeout=10)
    p1.terminate()


    if p1.exitcode is None:

        print(f'timeout')

    #path = os.path.join(os.path.dirname(__file__), '..', 'data', "stereocenter", "r_alanine.xyz")

    #path = "/Users/nilsvanstaalduinen/molbar/data/misc/pdb7m53.xyz"

    #print(Barcode(sys.argv[1]).barcode)

    #print(Barcode(path).barcode)

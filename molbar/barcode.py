#!/usr/bin/env python3

import numpy as np
from barcodes.connectivity_barcode import Connectivity
from barcodes.chirality_barcode import Chirality_Barcode
from barcodes.double_bond_barcode import DB_Barcode
from molecules.molecule import Molecule
from molecules.xyzfile import XYZ
from error import MolBarGenerationError
import sys


class Barcode:
    """
    Class to generate MolBar for a given molecule.

    Args:
        _path_to_file (str): path to .xyz file. Defaults to "coord.xyz"
        molecule (Molecule): molecule as Molecule object to calculate MolBar for.
        topology (list): Topology barcode
        topography_stereocenter (list): stereocenter barcode
        cistrans_ring (list): cis/trans barcode for rings
        cistrans_double_bond (list): cis/trans barcode for double bonds
        barcode (list): concatenated barcodes
    """

    def __init__(self, path="coord.xyz", geometry=None, elements=None) -> None:
        """
        Constructs all the necassary attributes for the Barcode object.
        Either the path to the .xyz file or the geometry and elements as np.ndarray must be specified.

        Args:
            path (str, optional): path to .xyz file. Defaults to "coord.xyz".
            geometry (np.ndarray, optional): cartesian coordinates of molecule. Defaults to None.
            elements (np.ndarray, optional): elements of atoms in molecule . Defaults to None.
        """

        self._path_to_file = path

        if isinstance(geometry, np.ndarray) == False and isinstance(elements, np.ndarray) == False:

            n_atoms, geometry, atoms = XYZ(self._path_to_file).read_file()

        else:
            n_atoms = len(elements)

        try:

            self.molecule = Molecule(
                geometry, atoms, n_atoms, Ring=True, Double_Bond=True)

            self.topology = Connectivity(self.molecule).calculate_barcode()

            topography = Chirality_Barcode(self.molecule)

            self.topography_stereocenter = topography.stereocenter_barcode

            self.topography_ring = topography.cistrans_ring_barcode

            self.topography_double_bond = DB_Barcode(
                self.molecule).cistrans_double_bond_barcode

            self.barcode = " ".join([str(digit) for digit in self.topology]) + " | " + " ".join([str(digit) for digit in self.topography_stereocenter]) + \
                " | " + " ".join([str(digit) for digit in self.topography_ring]) + \
                " | " + " ".join([str(digit) for digit in self.topography_double_bond])

        except:
            raise MolBarGenerationError(self._path_to_file)

if __name__ == '__main__':


    if len(sys.argv) == 1:
        print(Barcode().barcode)
    else:
        print(Barcode(sys.argv[1]).barcode)

#!/usr/bin/env python3

import numpy as np
from barcodes.topology import Topology
from barcodes.topography import Topography
from barcodes.types.ring import Ring
from molecules.molecule import Molecule
from molecules.xyzfile import XYZ
from exceptions.error import MolBarGenerationError
import sys
import time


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

            #start = time.time()

            self.molecule = Molecule(
                geometry, atoms, n_atoms)

            #end = time.time()

            #print("Molecule", end - start)

            #start = time.time()

            self.topology = Topology(self.molecule)

            #end = time.time()

            #print("Topology", end - start)

            self.topology_barcode = self.topology.barcode

            #start = time.time()  

            self.atomic_center = Topography(self.molecule, type="stereocenter")

            #end = time.time()

            #print("Atomic Center", end - start) 

            self.atomic_center_barcode = self.atomic_center.barcode

            #start = time.time()

            self.double_bond = Topography(self.molecule, type="double_bond")

            #end = time.time()

            #print("Double Bond", end - start)

            self.double_bond_barcode = self.double_bond.barcode

            #start = time.time()  

            self.ring = Topography(self.molecule, type="ring")

            #end = time.time()

            #print("Ring", end - start)

            self.ring_barcode = self.ring.barcode

            self.barcode = np.concatenate((self.topology.spectrum, self.atomic_center.spectrum, self.double_bond.spectrum, self.ring.spectrum))

            print(f"{self.topology_barcode} | {self.atomic_center_barcode} | {self.double_bond_barcode} | {self.ring_barcode}")

        except:
            raise MolBarGenerationError(self._path_to_file)

if __name__ == '__main__':


    if len(sys.argv) == 1:
        Barcode()
    else:
        Barcode(sys.argv[1])

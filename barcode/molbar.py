#!/usr/bin/env python3

import numpy as np
from barcodes.topology import Topology
from barcodes.topography import Topography
from barcodes.types.ring import Ring
from molecules.molecule import Molecule
from molecules.xyzfile import XYZ
from exceptions.error import MolBarGenerationError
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

    def __init__(self, path="coord.xyz", geometry=None, elements=None, gfn_version = 0, verbose = False) -> None:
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

            self.molecule = Molecule(self._path_to_file,
                    geometry, atoms, n_atoms, gfn_version, verbose)

            self.topology = Topology(self.molecule)   

            self.topology_barcode = self.topology.barcode

            self.atomic_center = Topography(self.molecule, type="stereocenter", verbose=verbose)

            self.atomic_center_barcode = self.atomic_center.barcode

            self.double_bond = Topography(self.molecule, type="double_bond", verbose=verbose)

            self.double_bond_barcode = self.double_bond.barcode

            self.ring = Topography(self.molecule, type="ring", verbose=verbose)

            self.ring_barcode = self.ring.barcode

            self.spectrum = np.concatenate((self.topology.spectrum, self.atomic_center.spectrum, self.double_bond.spectrum, self.ring.spectrum))

            self.barcode = f"{self.topology_barcode} | {self.atomic_center_barcode} | {self.double_bond_barcode} | {self.ring_barcode}"

            if verbose:

                self.debug = self.molecule.debug

                self.debug["atomic_center"] = self.atomic_center.debug

                self.debug["planar"] = self.double_bond.debug

                self.debug["ring"] = self.ring.debug

        except:

            raise MolBarGenerationError(self._path_to_file)

if __name__ == '__main__':

    if len(sys.argv) == 1:
        Barcode()
    else:
        Barcode(sys.argv[1])

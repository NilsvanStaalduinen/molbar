"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import Optional

class Printer:

    def __init__(
        self,
        n_atoms: Optional[int],
        energy: float,
        coordinates: np.ndarray,
        elements: np.ndarray,
        path: str,
        update=False,
    ) -> None:
        """
        Constructs a Printer object.

        Args:
            n_atoms (int, optional): number of atoms. If None, derived from coordinates length.
            energy (float): energy of the structure
            coordinates (np.ndarray): cartesian coordinates of the structure
            elements (np.ndarray): elements of the structure
            path (str): path to the output file
            update (bool, optional): Whether to append existing .xyz file. Defaults to False.
        """

        # Allow n_atoms to be None and derive from coordinates
        if n_atoms is None:
            self.n_atoms = len(coordinates)
        else:
            self.n_atoms = n_atoms

        self.energy = energy

        self.coordinates = coordinates

        self.elements = elements

        self.path = path

        if update:

            self.edit_mode = "a"

        else:

            self.edit_mode = "w"

    def print(self):

        with open(self.path, self.edit_mode) as output:

            print(self.n_atoms, file=output)
            print(f"energy: {self.energy}", file=output)

            for j in range(self.n_atoms):

                print(
                    "{:<4s}\t{:>11.12f}\t{:>11.12f}\t{:>11.12f}".format(
                        self.elements[j],
                        self.coordinates[j][0],
                        self.coordinates[j][1],
                        self.coordinates[j][2],
                    ),
                    file=output,
                )

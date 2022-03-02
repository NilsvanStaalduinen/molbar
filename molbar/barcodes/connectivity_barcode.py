import numpy as np
from molecules.molecule import Molecule


class Connectivity:
    """
    Class that represents the connectivity of atoms in the molecule.

    Args:
        connected_atoms (Molecule): molecule to calculate the connectivity barcode for.

    Methods:
        calculate_barcode(): Calculates barcode based on the connectivity of the atoms.
        calculate_matrix_diagonal(): Calculates diagonal for the connectivity barcode matrix.

    """

    def __init__(self, connected_atoms: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Connectivity object. 

        Args:
            connected_atoms (Molecule): molecule to calculate the connectivity barcode for.
        """

        connected_atoms.get_atomic_charges()

        connected_atoms.calculate_coordination_numbers()

        self._connected_atoms = connected_atoms

    def calculate_barcode(self) -> list:
        """
        Calculates barcode based on the connectivity of the atoms.

        Returns:
            list: connectivity barcode
        """

        matrix_diagonal = self.calculate_matrix_diagonal()

        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        non_diag_barcode_matrix = np.zeros(
            (self._connected_atoms.n_atoms, self._connected_atoms.n_atoms))

        non_diag_barcode_matrix[:, :] = matrix_diagonal

        non_diag_barcode_matrix = 0.5 * \
            (non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

        barcode_matrix = non_diag_barcode_matrix * \
            self._connected_atoms.cn_matrix+diagonal_barcode_matrix

        return np.array([int(np.round(x)) for x in np.linalg.eigh(barcode_matrix)[0]])

    def calculate_matrix_diagonal(self) -> list:
        """
        Calculates diagonal for the connectivity barcode matrix.

        Returns:
            list: diagonal of connectivity of barcode matrix
        """

        cn = self._connected_atoms.coordination_numbers

        chrg = self._connected_atoms.atomic_charges

        return [(cn[i]+1)*chrg[i] for i in range(self._connected_atoms.n_atoms)]

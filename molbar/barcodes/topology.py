import numpy as np
from molbar.molecules.molecule import Molecule


class Topology:
    """
    Class to determine a molecules' topology barcode.

    Args:
        connected_atoms (Molecule): molecule to calculate the topology barcode for.

    Methods:
        topology_barcode(): Determines the topology barcode.
        topology_diagonal(): Determines the diagonal for the topology barcode matrix.

    """

    def __init__(self, connected_atoms: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Topology object. 

        Args:
            connected_atoms (Molecule): molecule to calculate the topology barcode for.
        """

        self._connected_atoms = connected_atoms

        self.barcode = self.calc_barcode()

    def calc_barcode(self) -> np.ndarray:
        """
        Determines the topology barcode.

        Returns:
            np.ndarray: topology barcode
        """

        matrix_diagonal = self.topology_diagonal()

        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        off_diagonal_barcode_matrix = np.zeros(
            (self._connected_atoms.n_atoms, self._connected_atoms.n_atoms))

        off_diagonal_barcode_matrix[:, :] = matrix_diagonal

        off_diagonal_barcode_matrix = 0.5 * \
            (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

        barcode_matrix = off_diagonal_barcode_matrix * \
            self._connected_atoms.cn_matrix+diagonal_barcode_matrix

        spectrum = np.array([int(np.round(x,1)*10) for x in np.linalg.eigh(barcode_matrix)[0]])

        self.spectrum = spectrum

        return " ".join([str(eps) for eps in spectrum])


    def topology_diagonal(self) -> list:
        """
        Determines the diagonal for the topology barcode matrix.

        Returns:
            list: diagonal of of topology matrix
        """

        cn = self._connected_atoms.summed_coordination_number

        chrg = self._connected_atoms.atomic_charges

        return [(cn[i]+1)*chrg[i] for i in range(self._connected_atoms.n_atoms)]

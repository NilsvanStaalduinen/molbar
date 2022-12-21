import numpy as np
from molbar.molecule import Molecule

class Topology:
    """
    Class to determine a molecules' topology barcode.

    Args:
        connected_atoms (Molecule): molecule to calculate the topology barcode for.

    Methods:
        topology_barcode(): Determines the topology barcode.
        topology_diagonal(): Determines the diagonal for the topology barcode matrix.

    """

    def __init__(self, Mol: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Topology object. 

        Args:
            connected_atoms (Molecule): molecule to calculate the topology barcode for.
        """

        self._cn_matrix = Mol.cn_matrix

        self._atoms = Mol.atoms

        self._nuclei_charges = Mol.nuclei_charges

        self.topology()

        self.tautomer()

        
    def topology(self):

        cn = np.sum(self._cn_matrix, axis=1)

        self.spectrum = self.calc_spectrum(self._cn_matrix, cn, self._nuclei_charges)

    def tautomer(self):

        no_hydrogen_indices = [i for i, atom in enumerate(self._atoms) if atom != "H"]

        nuclei_charges_without_hydrogen = self._nuclei_charges[no_hydrogen_indices]

        cn_matrix_without_hydrogen = self._cn_matrix[np.ix_(no_hydrogen_indices, no_hydrogen_indices)]

        cn_without_hydrogen = np.sum(cn_matrix_without_hydrogen, axis=1)

        self.tautomer_spectrum = self.calc_spectrum(cn_matrix_without_hydrogen, cn_without_hydrogen, nuclei_charges_without_hydrogen)


    def calc_spectrum(self, cn_matrix, cn, nuclei_charges) -> np.ndarray:
        """
        Determines the topology spectrum.

        Returns:
            np.ndarray: topology barcode

        """

        atoms_in_spectrum = len(nuclei_charges)

        matrix_diagonal = self.topology_diagonal(atoms_in_spectrum, cn, nuclei_charges)

        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        off_diagonal_barcode_matrix = np.zeros(
            (atoms_in_spectrum, atoms_in_spectrum))

        off_diagonal_barcode_matrix[:, :] = matrix_diagonal

        off_diagonal_barcode_matrix = 0.5 * \
            (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

        barcode_matrix = off_diagonal_barcode_matrix * \
            cn_matrix+diagonal_barcode_matrix

        spectrum = np.array([int(np.round(x,1)*10) for x in np.linalg.eigh(barcode_matrix)[0]])

        return spectrum


    def topology_diagonal(self, atoms_in_spectrum, cn, nuclei_charges) -> list:
        """
        Determines the diagonal for the topology barcode matrix.

        Returns:
            list: diagonal of of topology matrix
        """

        return [(cn[i]+1)*nuclei_charges[i] for i in range(atoms_in_spectrum)]

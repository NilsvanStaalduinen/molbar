import numpy as np

class Topography:
    """
    Class to determine a molecules' topography barcode.

    Args:
        connected_atoms (Molecule): molecule to calculate the topology barcode for.

    Methods:
        topology_barcode(): Determines the topology barcode.
        topology_diagonal(): Determines the diagonal for the topology barcode matrix.

    """

    def __init__(self, indices: np.ndarray, fragment_priorities: np.ndarray, fragment_distances) -> None:
        
        self._n_fragments = len(fragment_priorities)

        self._indices = indices

        self._fragment_priorities = fragment_priorities

        self._fragment_distances = fragment_distances

        self.barcode = self.calc_barcode()

    def calc_barcode(self) -> str:

        diagonal = self._indices*self._fragment_priorities

        diagonal_barcode_matrix = np.diag(diagonal)

        non_diag_barcode_matrix = np.zeros((self._n_fragments, self._n_fragments))

        non_diag_barcode_matrix[:, :] = diagonal

        non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

        barcode_matrix = np.multiply(non_diag_barcode_matrix,self._fragment_distances)+diagonal_barcode_matrix

        spectrum = [int(np.round(np.round(eps,2))) for eps in np.linalg.eigh(barcode_matrix)[0]]

        return  " ".join([str(eps) for eps in spectrum])




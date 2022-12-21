import numpy as np
from molbar.molecule import Molecule

class Topography:

    def __init__(self, Mol: Molecule, type="enantiomeric") -> None:

        self._fragment_priorities = Mol.fragment_priorities

        self._n_fragments = len(self._fragment_priorities)

        if type == "enantiomeric":

            self._indices = Mol.enantiomeric_indices

        else:

            self._indices = Mol.diastereomeric_indices

        self._fragment_distances = Mol.fragment_distances

        self.spectrum = self.calc_spectrum()

    def calc_spectrum(self) -> str:

        diagonal = self._indices*self._fragment_priorities

        diagonal_barcode_matrix = np.diag(diagonal)

        non_diag_barcode_matrix = np.zeros((self._n_fragments, self._n_fragments))

        non_diag_barcode_matrix[:, :] = diagonal

        non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

        barcode_matrix = np.multiply(non_diag_barcode_matrix,self._fragment_distances)+diagonal_barcode_matrix

        spectrum = [int(np.round(np.round(eps,2))) for eps in np.linalg.eigh(barcode_matrix)[0]]

        return  spectrum




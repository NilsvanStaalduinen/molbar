import numpy as np

class Topography:

    def __init__(self) -> None:

        self.enantiomeric_spectrum = self.calc_topography_spectrum(self.enantiomeric_indices)

        self.diastereomeric_spectrum = self.calc_topography_spectrum(self.diastereomeric_indices)

    def calc_topography_spectrum(self, indices) -> str:

        diagonal = indices*self.fragment_priorities

        diagonal_barcode_matrix = np.diag(diagonal)

        non_diag_barcode_matrix = np.zeros((self.n_fragments,self.n_fragments))

        non_diag_barcode_matrix[:, :] = diagonal

        non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

        barcode_matrix = np.multiply(non_diag_barcode_matrix,self.fragment_distances)+diagonal_barcode_matrix

        spectrum = [int(np.round(np.round(eps,2))) for eps in np.linalg.eigh(barcode_matrix)[0]]

        return  spectrum




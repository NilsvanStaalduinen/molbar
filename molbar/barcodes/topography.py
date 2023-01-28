import numpy as np

class Topography:

    def __init__(self) -> None:

        self.enantiomeric_spectrum = self.calc_topography_spectrum(self.enantiomeric_indices, with_priorities=True)

        self.diastereomeric_spectrum = self.calc_topography_spectrum(self.diastereomeric_indices, with_priorities=False)

    def calc_topography_spectrum(self, indices, with_priorities=False) -> np.ndarray:
        """
        Determines the topography spectrum.

        Returns:
            np.ndarray: topology barcode

        """

        if with_priorities:

            matrix_diagonal = indices*self.fragment_priorities

        else:

            matrix_diagonal = indices.copy()

        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        off_diagonal_barcode_matrix = np.zeros(
            (self.n_fragments, self.n_fragments))

        off_diagonal_barcode_matrix[:, :] = matrix_diagonal

        off_diagonal_barcode_matrix = 0.5 * \
            (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

        barcode_matrix = off_diagonal_barcode_matrix * \
            self.fragment_cn_matrix+diagonal_barcode_matrix

        spectrum = np.array([int(x) for x in np.linalg.eigh(barcode_matrix)[0]])

        return spectrum

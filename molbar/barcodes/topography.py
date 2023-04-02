import numpy as np

class Topography:


    def calc_topography_spectrum(self, indices, with_priorities=False) -> np.ndarray:
        """
        This method calculates the topography spectrum given the indices and fragment priorities.

        Args:
        indices (np.ndarray): A 1D numpy array containing the indices.
        with_priorities (bool): A boolean flag indicating whether to include priorities. Default is False.

        Returns:
        A 1D numpy array containing the topography spectrum.
        """

        # If priorities are included, compute the diagonal matrix
        if with_priorities:
            matrix_diagonal = indices * self.fragment_priorities
        else:
            matrix_diagonal = indices.copy()

        # Compute the diagonal barcode matrix
        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        # Compute the off-diagonal barcode matrix
        off_diagonal_barcode_matrix = np.zeros((self.n_fragments, self.n_fragments))
        off_diagonal_barcode_matrix[:, :] = matrix_diagonal
        off_diagonal_barcode_matrix = 0.5 * (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

        # Compute the barcode matrix
        barcode_matrix = off_diagonal_barcode_matrix * self.fragment_cn_matrix + diagonal_barcode_matrix

        # Compute the eigenvalues of the barcode matrix and round them to the nearest integer
        spectrum = np.round(np.linalg.eigvalsh(barcode_matrix)).astype(int)

        return spectrum


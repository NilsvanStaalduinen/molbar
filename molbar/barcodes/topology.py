import numpy as np

class Topology:

    def get_tautomer_spectrum(self):
        """
        This method returns the tautomer spectrum.

        Returns:
            A 1D numpy array containing the tautomer spectrum.
        """

        # Get indices of all non-hydrogen atoms
        no_hydrogen_indices = [i for i, atom in enumerate(self.atoms) if atom != "H"]

        # Get charges for non-hydrogen atoms
        nuclei_charges_without_hydrogen = self.nuclei_charges[no_hydrogen_indices]

        # Get connectivity matrix for non-hydrogen atoms
        cn_matrix_without_hydrogen = self.cn_matrix[np.ix_(no_hydrogen_indices, no_hydrogen_indices)]

        # Get coordination numbers for non-hydrogen atoms
        cn_without_hydrogen = np.sum(cn_matrix_without_hydrogen, axis=1)

        # Calculate the adjacency spectrum using the relevant arrays
        return self.calculate_adjacency_spectrum(cn_matrix_without_hydrogen, cn_without_hydrogen, nuclei_charges_without_hydrogen)


    def get_topology_spectrum(self):
        """
        This method returns the topology spectrum.

        Returns:
            A 1D numpy array containing the topology spectrum.
        """

        return self.calculate_adjacency_spectrum(self.cn_matrix, self.coordination_number, self.nuclei_charges)

    def calculate_adjacency_spectrum(self, cn_matrix, charges, cn) -> np.ndarray:

        """
        Calculates the adjacency spectrum of a molecule.

        Args:
            cn_matrix (np.ndarray): A matrix representing the coordination numbers of each pair of atoms.
            charges (list): A list of the charges for each atom in the molecule.
            cn (list): A list of the coordination numbers for each atom in the molecule.

        Returns:
            An array containing the adjacency spectrum of the molecule, rounded to one decimal place and
            multiplied by 10 and converted to integers.
        """

        # Get the number of atoms in the adjacency matrix
        num_atoms = len(charges)

        # Calculate the matrix diagonal values
        matrix_diagonal = [(cn[i]+1)*charges[i] for i in range(num_atoms)]

        # Create the diagonal barcode matrix
        diagonal_barcode_matrix = np.diag(matrix_diagonal)

        # Create the off-diagonal barcode matrix
        off_diagonal_barcode_matrix = np.zeros((num_atoms, num_atoms))
        off_diagonal_barcode_matrix[:, :] = matrix_diagonal
        off_diagonal_barcode_matrix = 0.5 * (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

        # Create the barcode matrix
        barcode_matrix = off_diagonal_barcode_matrix * cn_matrix + diagonal_barcode_matrix

        # Calculate the eigenvalues of the barcode matrix and round them to one decimal point
        eigenvalues = np.linalg.eigh(barcode_matrix)[0]
        rounded_eigenvalues = np.array([int(np.round(x,1)*10) for x in eigenvalues])

        return rounded_eigenvalues



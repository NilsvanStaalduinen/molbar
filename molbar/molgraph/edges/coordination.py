import numpy as np


class Coordination:

    def __init__(self) -> None:

        pass

    def _define_rij0(self, include_all=False) -> np.ndarray:
        """
        Construct a matrix containing the sum of the covalent radii of the atoms. 

        Args:
            include_all (bool, optional): If all atoms in the molecule should be considered else only visible atoms. Defaults to False.

        Returns:
            np.ndarray: Matrix containing the sum of the covalent radii of the atoms.
        """

        # Get covalent radii of all atoms
        rcov = self.return_node_data(attribute="rcov", include_all=include_all)

        n_atoms = self.return_n_atoms(include_all=include_all)

        rij0 = np.zeros((n_atoms, n_atoms))

        for i, ith_rcov in enumerate(rcov):

            for j, jth_rcov in enumerate(rcov):

                if j > i:

                    # Sum of covalent radii of atoms i and j
                    rij0[i, j] += ith_rcov + jth_rcov

                    rij0[j, i] += ith_rcov + jth_rcov

        return rij0

    def _return_d3(self, rij_ratio: np.ndarray) -> np.ndarray:
        """
        Detemines the coordination number from the D3 dispersion correction found in 
        Stefan Grimme, Jens Antony, Stephan Ehrlich, and Helge KriegJ. Chem. Phys. 132, 154104 (2010); DOI:10.1063/1.3382344


        Args:
            rij_ratio (np.ndarray): matrix of (n_atoms, n_atoms) containing the ratio of the distance matrix and the matrix containing the sum of the covalent radii of the atoms.

        Returns:
            np.ndarray: returns array of shape (n_atoms,) containing the D3 coordination number of each atom.
        """

        k1 = 16

        k2 = 4./3.

        d3_matrix = 1/(1+np.exp(-k1*(k2*rij_ratio-1)))

        np.fill_diagonal(d3_matrix, 0)

        cn_d3 = np.sum(d3_matrix, axis=1)

        return cn_d3

    def _get_edges(self, include_all=False) -> list:
        """
        Determine whether there is an edge between two atoms or not based on the distance between them and a threshold.
        More information can be found in the SI of S. Spicher, S. Grimme, Angew. Chem. Int. Ed. 2020, 59, 15665.

        Args:
            include_all (bool, optional): If all atoms in the molecule should be considered else only visible atoms. Defaults to False.

        Returns:
            list: List of edges.
        """

        n_atoms = self.return_n_atoms(include_all=include_all)

        # Get distance matrix of all atoms
        rij = self.return_distance_matrix(include_all=include_all)

        np.fill_diagonal(rij, 1.0)

        # Get matrix containing the sum of the covalent radii of the atoms
        rij0 = self._define_rij0(include_all=include_all)

        r0 = rij0.copy()

        # Get ratio of distance matrix and matrix containing the sum of the covalent radii of the atoms
        rij_ratio = rij0/rij

        # Calculate the D3 coordination number for each atom.
        cn_d3 = self._return_d3(rij_ratio)

        # Get tabulated fit parameters for each element.
        cn_fak = self.return_node_data(
            attribute="cn_fak", include_all=include_all)

        per_fak = self.return_node_data(
            attribute="per_fak", include_all=include_all)

        en = self.return_node_data(
            attribute="en_pauling", include_all=include_all)

        for i in range(n_atoms):

            for j in range(n_atoms):

                if j > i:

                    # Calculate the shift of the sum of the covalent radii of the atoms based on the D3 coordination number. More Information can be found in the cited paper.

                    r_sft = (cn_fak[i]*cn_d3[i] + cn_fak[j]*cn_d3[j])*0.529177

                    delta_en = np.abs(en[i] - en[j])

                    k1 = 5e-3*(per_fak[i, 0] + per_fak[j, 0])

                    k2 = 5e-3*(per_fak[i, 1] + per_fak[j, 1])

                    factor = (1-k1*delta_en - k2*delta_en**2)

                    rij0[i, j] += r_sft

                    rij0[j, i] += r_sft

                    rij0[i, j] *= factor

                    rij0[j, i] *= factor

        indices = np.where(rij < rij0)

        return [row for row in np.column_stack(indices) if row[1] > row[0]], r0

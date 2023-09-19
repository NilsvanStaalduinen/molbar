import numpy as np
from scipy import special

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

    def _return_d3(self, rij, rij0) -> np.ndarray:
        """
        Detemines the coordination number from the D3 dispersion correction found in 
        Stefan Grimme, Jens Antony, Stephan Ehrlich, and Helge KriegJ. Chem. Phys. 132, 154104 (2010); DOI:10.1063/1.3382344


        Args:
            drij (np.ndarray): matrix of (n_atoms, n_atoms) containing the (rij-rij0)/rij0

        Returns:
            np.ndarray: returns array of shape (n_atoms,) containing the D3 coordination number of each atom.
        """

        #r0=(param%rcov(at(i))+param%rcov(at(j)))
        #    dr = (r-r0)/r0
       #     !> hier kommt die CN funktion hin
      #     erfCN = create_expCN(16.0d0,r,r0)
       #     erfCN = 0.5_wp * (1.0_wp + erf(kn*dr))
        #    cn(i) = cn(i) + erfCN
        #    cn(j) = cn(j) + erfCN

        #k1 = 16

        #k2 = 4./3.

        #d3_matrix = 1.0/(1.0+np.exp(-16.0*(4./3.*rij0/rij-1.0)))

        #np.fill_diagonal(d3_matrix, 0)


        drij = (rij-rij0)/rij0

        cn = 0.5 * (1.0 + special.erf(-7.5*drij))

        #cn = 1.0/(1.0+np.exp(-16.0*(4./3.*rij0/rij-1.0)))

        sum_cn = np.sum(cn, axis=1)

        sum_cn = np.log(1 + np.exp(4.4)) - np.log(1 + np.exp(4.4 - cn))

        return sum_cn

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

        """
        

        # Get ratio of distance matrix and matrix containing the sum of the covalent radii of the atoms
        drij = (rij-rij0)/rij0

        # Calculate the D3 coordination number for each atom.
        cn_d3 = self._return_d3(rij, rij0)

        # Get tabulated fit parameters for each element.
        cn_fak = self.return_node_data(
            attribute="cn_fak", include_all=include_all)

        per_fak = self.return_node_data(
            attribute="per_fak", include_all=include_all)

        en = self.return_node_data(
            attribute="en_pauling", include_all=include_all)
        
        rcov = self.return_node_data(
            attribute="rcov", include_all=include_all)
    
        
        for i in range(n_atoms):

            for j in range(n_atoms):

                if j > i:

                    # Calculate the shift of the sum of the covalent radii of the atoms based on the D3 coordination number. More Information can be found in the cited paper.

                    r_i = rcov[i]+cn_fak[i]*cn_d3[i]

                    r_j = rcov[j]+cn_fak[j]*cn_d3[j]

                    delta_en = np.abs(en[i] - en[j])

                    k1 = 5e-3*(per_fak[i, 0] + per_fak[j, 0])

                    k2 = 5e-3*(per_fak[i, 1] + per_fak[j, 1])

                    factor = (1-k1*delta_en - k2*delta_en**2)

                    rij0[i, j] = (r_i+r_j)*factor

                    rij0[j, i] = (r_j+r_i)*factor

        """
        indices = np.where(rij < 4./3.*rij0)

        return [row for row in np.column_stack(indices) if row[1] > row[0]], r0

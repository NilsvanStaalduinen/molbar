import numpy as np
from scipy.spatial import distance_matrix
from scipy.stats import rankdata

class RelativeConfIndex:

    def get_relconf_index(self, geometry: np.ndarray, charges:np.ndindex, n_core_atoms: int, integer=True) -> int or float:
        """
        Calculates the relative configuration index for a given geometry.

        Args:
            geometry (np.ndarray): Geometry of the molecule.
            charges (np.ndindex):  Charges of the atoms in the molecule.
            n_core_atoms (int):    Number of core atoms in the molecule.
            integer (bool, optional): Whether to return the index as an integer. Defaults to True.

        Returns:
            int or float: Relative configuration index.
        """
        n_atoms = geometry.shape[0]

        if (n_atoms == 1):

            return 0.0

        else:

            n_adjacent_atoms = n_atoms - n_core_atoms

            adjacent_priorties = np.array(rankdata(charges[-n_adjacent_atoms:], method="min", axis=0))

            rij = distance_matrix(geometry[-n_adjacent_atoms:,:], geometry[-n_adjacent_atoms:,:])

            np.fill_diagonal(rij, 1)

            p2 = np.outer(adjacent_priorties, adjacent_priorties.T)

            qij = np.multiply(p2*100, 1/rij)
        
            B = qij[np.triu_indices(n_adjacent_atoms, k = 1)].sum()

        if integer == True:

            return int(np.round(B,3))
        
        else:

            return B
        

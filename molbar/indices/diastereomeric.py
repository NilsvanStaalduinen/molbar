import numpy as np
from scipy.spatial import distance_matrix
from scipy.stats import rankdata

class DiastereomericIndex:

    def __init__(self, coord, masses) -> None:

        self.coord = coord

        self.masses = np.array(masses)
        
    def get_diastereomeric_index(self, integer=True):

        n_atoms = self.coord.shape[0]

        if (n_atoms == 1) & integer == True:

            return 0
        
        elif (n_atoms == 1) & integer == False:

            return 0.0
        
        else:

            n_adjacent_atoms = n_atoms - self.n_core_atoms

            adjacent_priorties = np.array(rankdata(self.masses[-n_adjacent_atoms:], method="min", axis=0))

            rij = distance_matrix(self.coord[-n_adjacent_atoms:,:], self.coord[-n_adjacent_atoms:,:])

            np.fill_diagonal(rij, 1)

            p2 = np.outer(adjacent_priorties, adjacent_priorties.T)

            qij = np.multiply(p2*100, 1/rij)

            Q = qij[np.triu_indices(n_adjacent_atoms, k = 1)].sum()

            if integer == True:

                B = int(np.round(Q,3))
            
                return B
            
            else:

                return Q
        

class DiastereomericIndexOld:

    def __init__(self, coord, masses) -> None:

        self.coord = coord

        self.masses = np.array(masses)
        
    def get_diastereomeric_index(self, integer=True):
        
        center = (self.coord.T *
                  self.masses).sum(axis=1)/sum(self.masses)

        centred_geometry = self.coord - center

        x_i = centred_geometry[:, 0]

        y_i = centred_geometry[:, 1]

        z_i = centred_geometry[:, 2]

        I_xx = np.sum(self.masses*(y_i**2+z_i**2))

        I_yy = np.sum(self.masses*(z_i**2+x_i**2))

        I_zz = np.sum(self.masses*(x_i**2+y_i**2))

        I_xy = - np.sum(self.masses*x_i*y_i)

        I_xz = - np.sum(self.masses*x_i*z_i)

        I_yz = - np.sum(self.masses*y_i*z_i)

        tensor = np.array([[I_xx, I_xy, I_xz],
                          [I_xy, I_yy, I_yz],
                          [I_xz, I_yz, I_zz]])
                          
        eigenvalues = np.linalg.eigvalsh(tensor)

        B = np.std(eigenvalues)

        if integer:

            return int(np.round(B)) 

        else:

            return B
        

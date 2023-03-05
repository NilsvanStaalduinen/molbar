import numpy as np

class DiastereomericIndex:

    def __init__(self, coord, masses) -> None:

        self.coord = coord

        self.masses = np.array(masses)
        
    def get_diastereomeric_index(self, integer=True):
        """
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
        """

        diff = self.coord.T[:, np.newaxis] - self.coord.T[:, :, np.newaxis]
        q = np.outer(self.masses, self.masses)
        sq_dist = 1/(np.sum(diff**2, axis=0)+np.diag([1e-15]*len(self.masses)))*q
        np.fill_diagonal(sq_dist, 0.0)
        B = np.sum(np.triu(np.sqrt(sq_dist)))
        
        if integer:

            return int(np.round(B)) 

        else:

            return B
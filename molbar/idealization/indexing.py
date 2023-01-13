import numpy as np
from molbar.idealization.idealization import Idealization
from molbar.helper.cartesian_distance_matrix import CartesianDistanceMatrix

class Indexing(Idealization):

    def __init__(self, n_atoms, geometry, atoms, n_core_atoms, priorities, distance_matrix, bonds, angles, dihedrals, file="coord.xyz", fragment_id=0, debug=False) -> None:
        
        self.file = file
        
        self.debug = debug

        self.fragment_id = fragment_id

        self.debug_path = self.file.replace(".xyz", "")

        self.n_atoms = n_atoms

        self.geometry = geometry

        self.atoms = atoms

        self.n_core_atoms = n_core_atoms

        self.priorities = priorities

        self.distance_matrix = distance_matrix

        self.bonds = bonds

        self.angles = angles

        self.dihedrals = dihedrals

        self.idealize_geometry()

        self.get_indices()

    def idealize_geometry(self):

        Idealization.__init__(self)

    def get_indices(self):

        self.diastereomeric_index = self.get_diastereomeric_index()

        all_angles = all([angle == 109.47 for angle in self.angles])

        if (self.n_atoms ==4) & (self.n_core_atoms == 1) & (self.atoms[0] == "N") & (all_angles == True):

            self.enantiomeric_index == 0

        else:

            self.enantiomeric_index = self.get_enantiomeric_index()

    def get_enantiomeric_index(self):

        inv_cart_distance_matrix = CartesianDistanceMatrix(self.n_atoms, self.idealized_geometry).inv_cart_distance_matrix

        B = np.zeros((self.n_atoms, self.n_atoms))

        B[:, :] = self.priorities

        B = 0.5*(B + B.transpose())

        B = np.multiply(B, inv_cart_distance_matrix)

        R = np.zeros((self.n_atoms, self.n_atoms, 3))

        for mu, r in enumerate(self.idealized_geometry):

            R[mu, mu] = r

        BR = np.einsum("ij, jkl -> ikl", B, R)

        RB = np.einsum("ijl, jk -> ikl", R, B)

        P = (BR-RB)

        BP = np.einsum("ij, jkl -> ikl", B, P)

        PB = np.einsum("ijl, jk -> ikl", P, B)

        PP = -(BP-PB)

        BPP = np.einsum("ij, jkl -> ikl", B, PP)

        PPB = np.einsum("ijl, jk -> ikl", PP, B)

        PPP = (BPP-PPB)

        K = np.zeros((self.n_atoms, self.n_atoms, 3))

        for mu in range(self.n_atoms):
            for nu in range(self.n_atoms):

                K[mu, nu] += np.cross(P[mu, nu], PP[mu, nu])

        ae = np.einsum("ijl, jkm -> ik", K, PPP)

        index = np.trace(ae)/self.n_atoms

        if index > 10:

            return 1

        elif index < -10:

            return -1

        else:

            return 0

    def get_diastereomeric_index(self):

        center = (self.idealized_geometry.T *
                  self.priorities).sum(axis=1)/sum(self.priorities)

        centred_geometry = self.idealized_geometry - center

        x_i = centred_geometry[:, 0]

        y_i = centred_geometry[:, 1]

        z_i = centred_geometry[:, 2]

        I_xx = np.sum(self.priorities*(y_i**2+z_i**2))

        I_yy = np.sum(self.priorities*(z_i**2+x_i**2))

        I_zz = np.sum(self.priorities*(x_i**2+y_i**2))

        I_xy = - np.sum(self.priorities*x_i*y_i)

        I_xz = - np.sum(self.priorities*x_i*z_i)

        I_yz = - np.sum(self.priorities*y_i*z_i)

        tensor = np.array([[I_xx, I_xy, I_xz],
                          [I_xy, I_yy, I_yz],
                          [I_xz, I_yz, I_zz]])
                          
        eigenvalues = np.linalg.eigvalsh(tensor)

        return int(np.round(np.std(eigenvalues)))






    

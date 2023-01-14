import numpy as np
from molbar.helper.cartesian_distance_matrix import CartesianDistanceMatrix

class EnantiomericIndex:

    def __init__(self) -> None:
        
        pass

    def get_enantiomeric_index(self):

        inv_cart_distance_matrix = CartesianDistanceMatrix(self.n_atoms, self.current_geometry).inv_cart_distance_matrix

        B = np.zeros((self.n_atoms, self.n_atoms))

        B[:, :] = self.priorities

        B = 0.5*(B + B.transpose())

        B = np.multiply(B, inv_cart_distance_matrix)

        R = np.zeros((self.n_atoms, self.n_atoms, 3))

        for mu, r in enumerate(self.current_geometry):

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
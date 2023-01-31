import numpy as np
import molbar.idealization.indices.odp as odp
import time


class EnantiomericIndex:

    def __init__(self) -> None:
        
        pass

    def get_enantiomeric_index(self):

        if self.n_atoms == 5:

            return self.get_bannwarth_4()

        elif self.n_atoms == 4:

            return self.get_bannwarth_3()

        else:

            return self.get_odp()

    def get_odp(self):

        fgeometry = np.asfortranarray(self.idealized_geometry)

        fpriorities = np.asfortranarray(self.priorities)

        G_os= odp.odp.get_index(self.n_atoms, fgeometry, fpriorities)

        if G_os > 0.1:

            return 1

        elif G_os < -0.1:

            return -1 

        else:

            return 0

    def get_bannwarth_4(self):

        geometry = self.idealized_geometry[1:] - self.idealized_geometry[0]

        prio = np.array(self.priorities)[1:]

        if len(set(prio)) == 4: 

            idx = prio.argsort()[-3:]

            det = np.linalg.det(np.array([geometry[idx[0]], geometry[idx[1]], geometry[idx[2]]]))

            if det > 0.5:

                return 1

            elif det < 0.5:

                return -1

            else:

                return 0

        else:

            return 0

    def get_bannwarth_3(self):

        geometry = self.idealized_geometry[1:] - self.idealized_geometry[0]

        prio = np.array(self.priorities)[1:]

        if len(set(prio)) == 3: 

            idx = prio.argsort()[-3:]

            det = np.linalg.det(np.array([geometry[idx[0]], geometry[idx[1]], geometry[idx[2]]]))

            if det > 0.5:

                return 1

            elif det < -0.5:

                return -1

            else:

                return 0

        else:

            return 0


    def get_luzanov_index(self):

        B = np.zeros((self.n_atoms, self.n_atoms))

        for bond in self.bonds:

            B[bond[0],bond[1]] += 1

            B[bond[1],bond[0]] += 1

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

        PPP = -(BPP-PPB)

        K = np.cross(P, PP,axisa=2, axisb=2)

        ae = np.einsum("ijl, jkm -> ik", K, PPP)

        trace = np.trace(ae)

        print(trace)
    
        if trace >= 1:

            return +1

        elif trace < -1:

            return -1

        else:

            return 0

  


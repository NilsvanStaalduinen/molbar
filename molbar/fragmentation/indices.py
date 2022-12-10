import numpy as np
from molbar.idealization.ideal_atomic_fragment import Ideal_Atomic_Fragment
from molbar.idealization.ideal_double_bond import Ideal_Double_Bond
from molbar.helper.vector import Vector
from molbar.force_field.opt import ForceFieldOpt
import networkx as nx

class Fragment:

    def __init__(self, fragment: dict, geometry: np.ndarray,  elements: np.ndarray, geometry_classes: np.ndarray, fragment_id: int, path) -> None:

        self._core_atoms = fragment["core_atoms"]

        self._adjacent_atoms = fragment["adjacent_atoms"]

        self._priorities = fragment["atom_priorities"]

        self._n_atoms = len(self._priorities)

        self._all_atoms = list(fragment["all_atoms"])

        self._fragment_geometry = geometry[self._all_atoms]
        
        self._fragment_elements = elements[self._all_atoms]
        
        self._core_atoms_for_adjacent_atoms = fragment["core_atoms_for_adjacent_atoms"]

        self._all_fixed_atoms = fragment["all_fixed_atoms"]

        self._bonds = fragment["bonds"]

        self._graph = fragment["graph"]

        self._type = fragment["type"]

        self._constraints = fragment["constraints"]

        self.distance_matrix = self.get_inner_fragment_distance_matrix()

        self._geometry_classes = geometry_classes

        if self._type == "atomic":

            self.ideal_geometry = Ideal_Atomic_Fragment(self._n_atoms, self._fragment_elements, self._fragment_geometry, self._geometry_classes[self._all_atoms[0]]).return_values()


        elif self._type == "bond":

            self.ideal_geometry = Ideal_Double_Bond(self._n_atoms, self._fragment_elements, self._fragment_geometry, self._all_atoms, self._graph, self._geometry_classes[self._all_atoms[:2]]).return_values()

        else:

            for constraint in self._constraints:

                if constraint[1] == "atomic":

                    fixed_atoms = np.array(constraint[0])

                    constrained_geometry_class = self._geometry_classes[self._all_atoms[fixed_atoms[0]]]

                    constrained_geometry = self._fragment_geometry[fixed_atoms]

                    constrained_elements = self._fragment_elements[fixed_atoms]

                    constrained_ideal_geometry =  Ideal_Atomic_Fragment(len(fixed_atoms), constrained_elements, constrained_geometry, constrained_geometry_class).return_values()

                    self._fragment_geometry[fixed_atoms] = constrained_ideal_geometry

                if constraint[1] == "bond":

                    fixed_atoms = np.array(constraint[0])

                    constrained_geometry = self._fragment_geometry[fixed_atoms]

                    constrained_elements = self._fragment_elements[fixed_atoms]

                    constrained_ideal_geometry = Ideal_Double_Bond(len(fixed_atoms), constrained_elements, constrained_geometry, fixed_atoms, self._graph, self._geometry_classes[fixed_atoms[:2]]).return_values()

                    self._fragment_geometry[fixed_atoms] = constrained_ideal_geometry


            self.ideal_geometry = ForceFieldOpt(self._fragment_geometry, self._n_atoms, self._fragment_elements, self._bonds, self._core_atoms,self._all_fixed_atoms, self._adjacent_atoms, self._core_atoms_for_adjacent_atoms, k=1e3, charge_product=1.0, file_path=path, fragment_id=fragment_id, verbose=True).opt()

        self.enantiomeric_index = self.get_enantiomeric_index()

        self.diastereomeric_index = self.get_diastereomeric_index()

    def get_inner_fragment_distance_matrix(self):

        nx_graph = nx.Graph()

        nx_graph.add_nodes_from(list(range(self._n_atoms)))

        edges = [tuple(bond) for bond in self._bonds]

        nx_graph.add_edges_from(edges)

        distances = dict(nx.all_pairs_shortest_path_length(nx_graph))

        distance_matrix = np.array([[distances[vertex][i] for i in range(self._n_atoms)] for vertex in distances.keys()])

        return distance_matrix

    def get_enantiomeric_index(self):

        B = np.zeros((self._n_atoms, self._n_atoms))

        B[:, :] = self._priorities

        B = 0.5*(B + B.transpose())

        B = np.multiply(B, self.distance_matrix)

        R = np.zeros((self._n_atoms, self._n_atoms, 3))

        for mu, r in enumerate(self.ideal_geometry):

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

        K = np.zeros((self._n_atoms, self._n_atoms, 3))
        
        for mu in range(self._n_atoms):
            for nu in range(self._n_atoms):

                K[mu, nu] += np.cross(P[mu,nu], PP[mu,nu])
        
        ae = np.einsum("ijl, jkm -> ik", K, PPP)

        index = np.trace(ae)/(self._n_atoms**2*np.linalg.norm(PPP))

        if index > 10:

            return 1

        elif index < -10:

            return -1 

        else:

            return 0


    def get_ODP_index(self) -> float:
        """
        Calculates the chirality index for a given atom in a molecule based on the Osipov-Pickup-Dunmur-Index.
        Args:
            integer (bool, optional): [description]. Defaults to True.

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """

        G = 0

        for i in range(1,self._n_atoms):

            for j in range(1,self._n_atoms):

                for k in range(1,self._n_atoms):

                    for l in range(1,self._n_atoms):

                        if (i != j) and (k != l) and (i != l) and (j != k):

                            u_ij = Vector(
                                self.ideal_geometry[[i,j]]).unit_vector()

                            u_kl = Vector(
                                self.ideal_geometry[[k,l]]).unit_vector()

                            u_il = Vector(
                                self.ideal_geometry[[i,l]]).unit_vector()

                            u_jk = Vector(
                                self.ideal_geometry[[j,k]]).unit_vector()

                            u_cross_ijkl = np.cross(u_ij, u_kl)

                            u_ijklil = np.dot(u_cross_ijkl, u_il)

                            u_ijjk = np.dot(u_ij, u_jk)

                            u_jkkl = np.dot(u_jk, u_kl)

                            m_ijkl = np.prod(self._priorities[[i,j,k,l]])

                            r_ij = np.linalg.norm(u_ij)

                            G += m_ijkl*u_ijklil*u_ijjk*u_jkkl

        G_s = 24/(3*self._n_atoms**4)*G 

        if G_s > 1:

            return 1

        elif G_s < -1:

            return -1

        else:

            return 0
    
    def get_diastereomeric_index(self):

        center = (self.ideal_geometry.T*self._priorities).sum(axis=1)/sum(self._priorities)

        centred_geometry = self.ideal_geometry - center

        x_i = centred_geometry[:, 0]

        y_i = centred_geometry[:, 1]

        z_i = centred_geometry[:, 2]

        I_xx = np.sum(self._priorities*(y_i**2+z_i**2))

        I_yy = np.sum(self._priorities*(z_i**2+x_i**2))

        I_zz = np.sum(self._priorities*(x_i**2+y_i**2))

        I_xy = - np.sum(self._priorities*x_i*y_i)

        I_xz = - np.sum(self._priorities*x_i*z_i)

        I_yz = - np.sum(self._priorities*y_i*z_i)

        tensor = np.array([[I_xx, I_xy, I_xz],
                          [I_xy, I_yy, I_yz],
                          [I_xz, I_yz, I_zz]])

        eigenvalues = np.linalg.eigvalsh(tensor)

        return int(np.round(np.std(eigenvalues)))
    






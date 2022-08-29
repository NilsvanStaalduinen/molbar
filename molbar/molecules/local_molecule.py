import os
import json
from re import X
import numpy as np
from coordinates.zmatrix import Geometry_in_ZMatrix
from coordinates.xyz import Geometry_in_XYZ
from coordinates.vector import Vector
from molecules.xyzfile import XYZ


class Local_Molecule:
    """
    A class to represent molecule containing all important attributes of a local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

    Methods:
    idealize_geometry(self, best_fit: str, new_distances_based_on_rank: list): Transforms the input geometry to a geometry with ideal angles and dihedrals 
        based on best_fit (keyword as in ideal geometries of VSEPR-model) and bond length set to values in new_distances_based_on_rank. -> np.ndarray()        
    osipov_pickup_dunmur_idx(self, integer=True): Calculates the chirality index for a given atom in a molecule based on the Osipov-Pickup-Dunmur-Index.

    chirality_idx4(self, rank: list): Calculates the chirality index based on the rank of four substiutents. -> int
    chirality_idx3(self, rank: list): Calculates the chirality index based on the rank of three substiutents. -> int
    """

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, geometry_class: str, rank: list, replace=True) -> None:
        """
        Constructs all the necassary attributes for the local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

        Args:
            n_atoms (int): number of atoms in the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray): cartesian coordinates of the molecule
            geometry_class (str): geometry class (one of those from the VSEPR-model) of local molecule
            rank (list): priorities of substituents around center atom (more or less according to IUPAC) 

        """
        self.n_atoms = n_atoms

        self.atoms = atoms

        self.geometry_class = geometry_class

        self.ordered_geometry, self.ordered_atoms, self.ordered_rank = self.order_geometry(
            geometry, atoms, rank)

        self.ideal_geometry = self.idealize_geometry()

        if atoms[0] == "Ru":
            Geometry_in_XYZ(self.ideal_geometry, self.ordered_atoms).write_xyz_file("/Users/nilsvanstaalduinen/datamolbar/from_Anne/1/test.xyz")

        if replace == True:

            self.ideal_geometry = self.ideal_geometry[1:]

        if geometry_class == "tetrahedral":

            self.chirality_index = self.chirality_idx4(rank)

        elif geometry_class == "trigonal_pyramidal":

            self.chirality_index = self.chirality_idx3(rank)

        else:
            self.chirality_index = self.center_of_priority()

            #self.chirality_index = self.osipov_pickup_dunmur_idx()

    def idealize_geometry(self) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals.

        Args:
            geometry (np.ndarray): cartesian coordinates of local molecule.
            rank_of_local_atoms (list): rank for the groups around center atom.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """

        _, distance_idx, actual_angles, angles_idx, actual_dihedrals, dihedrals_idx = Geometry_in_XYZ(
            self.ordered_geometry, self.atoms).write_zmatrix()

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        ideal_angles = [min(ideal_geometries[self.geometry_class]["angles"], key=lambda x:abs(
            x-angle)) for angle in actual_angles]

        ideal_dihedrals = [min(ideal_geometries[self.geometry_class]["dihedral"], key=lambda x:abs(
            x-angle)) for angle in actual_dihedrals]

        if self.atoms[0] == "Ru":
            print(actual_angles, actual_dihedrals)
            print(ideal_angles, ideal_dihedrals)

        idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.ordered_rank,
                                                 angles_idx, ideal_angles, dihedrals_idx, ideal_dihedrals).write_xyz()

        # Geometry_in_XYZ(
        #    idealized_geometry, self.atoms).write_xyz_file("/Users/nilsvanstaalduinen/datamolbar/trigonal_bipyramidal/36/ideal.xyz")

        return idealized_geometry

    def order_geometry(self, geometry: list, elements:list, rank: list):
        """ Reordering the geometry input so that subsequent vectors are linearly independent. Reordering list of priorities in the same order. 

        Returns:
            ordered_geometry (np.ndarray): ordered geometry
            ordered_rank (list): ordered rank
        """

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        ideal_angles = ideal_geometries[self.geometry_class]["angles"]

        lin_dependent_pairs = []

        lin_dependent_vectors = []

        for i in range(1, len(geometry)):

            for j in range(1, len(geometry)):

                if j > i:

                    angle = Vector(
                        geometry[i], geometry[0], geometry[j]).calculate_angle()

                    ideal_angle = min(ideal_angles, key=lambda x: abs(x-angle))

                    if ideal_angle == 180.0:

                        lin_dependent_pairs.append([i, j])

                        lin_dependent_vectors.append(i)

                        lin_dependent_vectors.append(j)

        if len(lin_dependent_pairs) > 0:

            lin_dependent_pairs = np.array(lin_dependent_pairs)

            non_lin_dependent_indices = list(
                set(range(1, len(geometry))) - set(lin_dependent_vectors))

            new_indices = np.concatenate(
                ([0], lin_dependent_pairs[:, 0], non_lin_dependent_indices, lin_dependent_pairs[:, 1])).astype(int)

            ordered_geometry = geometry[new_indices]

            ordered_rank = rank[np.array(new_indices[1:])-1]

            ordered_atoms = elements[new_indices]

            return ordered_geometry,ordered_atoms, ordered_rank

        else:

            return geometry, elements, rank

    def inertia_tensor_index(self):

        x_i = self.ordered_geometry[1:, 0]

        y_i = self.ordered_geometry[1:, 1]

        z_i = self.ordered_geometry[1:, 2]

        I_xx = np.sum(self.ordered_rank*(y_i**2+z_i**2))

        I_yy = np.sum(self.ordered_rank*(z_i**2+x_i**2))

        I_zz = np.sum(self.ordered_rank*(x_i**2+y_i**2))

        I_xy = - np.sum(self.ordered_rank*x_i*y_i)

        I_xz = - np.sum(self.ordered_rank*x_i*z_i)

        I_yz = - np.sum(self.ordered_rank*y_i*z_i)

        tensor = np.array([[I_xx, I_xy, I_xz],
                          [I_xy, I_yy, I_yz],
                          [I_xz, I_yz, I_zz]])

        eigenvalue, eigenvector = np.linalg.eigh(tensor)


        return int(round(np.linalg.det(eigenvalue*eigenvector)))

    def center_of_priority(self):
        """
        Isomeric index based on the norm of summed priority vectors.

        Returns:
            _type_: _description_
        """

        #index = self.inertia_tensor()

        center_of_priority = np.array([0, 0, 0])

        for vector in self.ideal_geometry:

            center_of_priority = np.add(
                center_of_priority, np.linalg.norm(vector)*vector)

        #angle = Vector(axes_of_inertia[-1], [0,0,0], center_of_priority).calculate_angle()/180*np.pi

        #index = round(np.sin(angle)*np.linalg.norm(center_of_priority)*10)

        index = round(np.linalg.norm(center_of_priority)*10)

        return int(index)

    def osipov_pickup_dunmur_idx(self, integer=True) -> float:
        """
        OLD VERSION of Chirality index, Calculates the chirality index for a given atom in a molecule based on the Osipov-Pickup-Dunmur-Index.
        Args:
            integer (bool, optional): [description]. Defaults to True.

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """

        G = 0

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                for k in range(self.n_atoms):

                    for l in range(self.n_atoms):

                        if (i != j) and (k != l) and (i != l) and (j != k):

                            u_ij = Vector(
                                self.ideal_geometry[i], self.ideal_geometry[j]).unit_vector()

                            u_kl = Vector(
                                self.ideal_geometry[k], self.ideal_geometry[l]).unit_vector()

                            u_il = Vector(
                                self.ideal_geometry[i], self.ideal_geometry[l]).unit_vector()

                            u_jk = Vector(
                                self.ideal_geometry[j], self.ideal_geometry[k]).unit_vector()

                            u_ijklil = np.dot(np.cross(u_ij, u_kl), u_il)

                            u_ijjk = np.dot(u_ij, u_jk)

                            u_jkkl = np.dot(u_jk, u_kl)

                            G += u_ijklil*u_ijjk*u_jkkl

        if integer == False:

            return G

        else:

            if G > 0.1:

                return 1

            elif G < -0.1:

                return -1

            else:

                return 0

    def chirality_idx4(self, rank: list):
        """
        Calculates the chirality index based on the rank of four substiutents.
        Args:
            rank (list, optional): rank indices for substituents

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """

        G = 0

        sorted_rank = sorted(rank)

        masses_rank = {value: [i for i in range(
            len(rank)) if rank[i] == value] for value in sorted(set(rank))}

        for l in masses_rank[sorted_rank[0]]:

            for i in masses_rank[sorted_rank[-1]]:

                if i != l:

                    for j in masses_rank[sorted_rank[-2]]:

                        if j != i and j != l:

                            for k in masses_rank[sorted_rank[-3]]:

                                if k != j and k != i and k != l:

                                    det = np.linalg.det(np.array(
                                        [self.ideal_geometry[i], self.ideal_geometry[j], self.ideal_geometry[k]]))

                                    G += det/np.abs(det)

        try:
            return int(G)

        except ValueError:

            return 0

    def chirality_idx3(self, rank: list):
        """
        Calculates the chirality index based on the rank of three substiutents.
        Args:
            rank (list, optional): rank indices for substituents

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """

        G = 0

        sorted_rank = sorted(rank)

        masses_rank = {value: [i for i in range(
            len(rank)) if rank[i] == value] for value in sorted(set(rank))}

        for i in masses_rank[sorted_rank[-1]]:

            for j in masses_rank[sorted_rank[-2]]:

                if j != i:

                    for k in masses_rank[sorted_rank[-3]]:

                        if k != j and k != i:

                            det = np.linalg.det(
                                np.array([self.ideal_geometry[i], self.ideal_geometry[j], self.ideal_geometry[k]]))

                            G += det/np.abs(det)
        try:

            return int(G)

        except ValueError:

            return 0

    def cis_trans(self, rank):

        rank_dict = {}

        for i, value in zip(range(len(rank)), rank):

            if value not in rank_dict.keys():

                rank_dict[value] = [i]

            else:

                rank_dict[value].append(i)

        if len(set(rank)) == 4:

            max_key = np.max(list(rank_dict.keys()))

            index = rank_dict[max_key]

            ith_atom = index[0]

            angles = {}

            for jth_atom in range(len(rank)):

                if ith_atom != jth_atom:

                    rank_jth_atom = rank[jth_atom]

                    angles[rank_jth_atom] = np.abs(Vector(
                        self.ideal_geometry[ith_atom+1], self.ideal_geometry[0], self.ideal_geometry[jth_atom+1]).calculate_angle())

            rank_opposite_atom = max(angles, key=angles.get)

            if rank_opposite_atom == 3:

                return 1

            elif rank_opposite_atom == 2:

                return 0

            elif rank_opposite_atom == 1:

                return -1

            else:

                return 0

        elif len(set(rank)) == 3:

            for _ in range(len(rank_dict.keys())):

                max_key = np.max(list(rank_dict.keys()))

                indices = rank_dict[max_key]

                if len(indices) != 2:

                    rank_dict.pop(max_key, None)

                    continue

            ith_atom = indices[0]

            jth_atom = indices[1]

            angle = np.abs(Vector(
                self.ideal_geometry[ith_atom+1], self.ideal_geometry[0], self.ideal_geometry[jth_atom+1]).calculate_angle())

            if angle > 135 and angle < 225:

                return -1

            else:
                return 1

        elif (len(set(rank)) == 2) and (np.max([len(v) for k, v in rank_dict.items()]) < 3):

            indices = rank_dict[np.max(list(rank_dict.keys()))]

            ith_atom = indices[0]

            jth_atom = indices[1]

            angle = np.abs(Vector(
                self.ideal_geometry[ith_atom+1], self.ideal_geometry[0], self.ideal_geometry[jth_atom+1]).calculate_angle())

            if angle > 135 and angle < 225:

                return -1

            else:
                return 1

        else:

            return 0

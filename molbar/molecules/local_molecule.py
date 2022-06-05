import os
import json
import numpy as np
from geometrical_object.zmatrix import Geometry_in_ZMatrix
from geometrical_object.xyz import Geometry_in_XYZ
from geometrical_object.vector import Vector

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

        self.geometry = self.idealize_geometry(geometry, geometry_class, rank)

        if replace == True:

            self.geometry = self.geometry[1:]

        if self.n_atoms == 5:

            self.chirality_index = self.chirality_idx4(rank)

        elif self.n_atoms == 4:

            self.chirality_index = self.chirality_idx3(rank)

        else:
            
            self.chirality_index = self.osipov_pickup_dunmur_idx()

    
    def idealize_geometry(self, geometry: list, geom_class: str, rank_of_local_atoms: list) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals.

        Args:
            geom_class (str): ideal geometry, one of: linear_cn1, linear_cn2, bent, trigonal_planar, tetrahedral, trigonal_pyramidal, 
                trigonal_bipyramidal, octahedral, seesaw, t_shaped, trigonal_planar, square_pyramidal, square_planar
            rank_of_local_atoms (list): rank for the groups around center atom.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """

        _, distance_idx, actual_angles, angles_idx, actual_dihedrals, dihedrals_idx = Geometry_in_XYZ(
            geometry, self.atoms).write_zmatrix()

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        if geom_class == "seesaw":
            
            actual_dihedrals[np.argmax(actual_dihedrals)] += 20

            actual_dihedrals[np.argmin(actual_dihedrals)] += -20

        ideal_angles = [min(ideal_geometries[geom_class]["angles"], key=lambda x:abs(
            x-angle)) for angle in actual_angles]

        ideal_dihedrals = [min(ideal_geometries[geom_class]["dihedral"], key=lambda x:abs(
            x-angle)) for angle in actual_dihedrals]

        idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, rank_of_local_atoms,
                                                angles_idx, ideal_angles, dihedrals_idx, ideal_dihedrals).write_xyz()
        if geom_class == "epoxide":
            print(idealized_geometry)

        return idealized_geometry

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
                                self.geometry[i], self.geometry[j]).unit_vector()

                            u_kl = Vector(
                                self.geometry[k], self.geometry[l]).unit_vector()

                            u_il = Vector(
                                self.geometry[i], self.geometry[l]).unit_vector()

                            u_jk = Vector(
                                self.geometry[j], self.geometry[k]).unit_vector()

                            u_ijklil = np.dot(np.cross(u_ij, u_kl), u_il)

                            u_ijjk = np.dot(u_ij, u_jk)

                            u_jkkl = np.dot(u_jk, u_kl)

                            G +=  u_ijklil*u_ijjk*u_jkkl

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

                                    det = np.linalg.det(np.array([self.geometry[i], self.geometry[j], self.geometry[k]]))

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
                                np.array([self.geometry[i], self.geometry[j], self.geometry[k]]))

                            G += det/np.abs(det)
        try:
            
            return int(G)

        except ValueError:

            return 0


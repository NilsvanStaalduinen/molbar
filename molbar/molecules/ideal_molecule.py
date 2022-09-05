import os
import json
import numpy as np
from coordinates.zmatrix import Geometry_in_ZMatrix
from coordinates.xyz import Geometry_in_XYZ
from coordinates.vector import Vector
from molecules.xyzfile import XYZ


class Ideal_Molecule:
    """
    A class to idealize a local molecular object according to VSEPR.

    Methods:
    idealize_geometry(self, best_fit: str, new_distances_based_on_rank: list): Transforms the input geometry to a geometry with ideal angles and dihedrals 
        based on best_fit (keyword as in ideal geometries of VSEPR-model) and bond length set to values in new_distances_based_on_rank. -> np.ndarray()        
    osipov_pickup_dunmur_idx(self, integer=True): Calculates the chirality index for a given atom in a molecule based on the Osipov-Pickup-Dunmur-Index.

    chirality_idx4(self, rank: list): Calculates the chirality index based on the rank of four substiutents. -> int
    chirality_idx3(self, rank: list): Calculates the chirality index based on the rank of three substiutents. -> int
    """

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, geometry_class: str, rank: np.ndarray, replace=True) -> None:
        """
        Constructs all the necassary attributes for the local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

        Args:
            n_atoms (int): number of atoms in the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray): cartesian coordinates of the molecule
            geometry_class (str): geometry class (one of those from the VSEPR-model) of local molecule
            rank (list): priorities of substituents around center atom (more or less according to IUPAC) 

        """

        self._natoms = n_atoms

        self.geometry_class = geometry_class

        self._geometry, self.atoms, self.rank = self.order_geometry(geometry, atoms, rank)

        self.ideal_geometry = self.idealize_geometry()


        
     
    def order_geometry(self, geometry: np.ndarray, elements: np.ndarray, rank: np.ndarray):
        """ Reordering the geometry input so that subsequent vectors are linearly independent.
            Reordering list of priorities as well as list of elements in the same order. 

        Returns:
            ordered_geometry (np.ndarray): ordered geometry
            ordered_atoms (np.ndarray): ordered chemical elements 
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
                set(range(1, self._natoms)) - set(lin_dependent_vectors))

            new_indices = np.concatenate(
                ([0], lin_dependent_pairs[:, 0], non_lin_dependent_indices, lin_dependent_pairs[:, 1])).astype(int)

            ordered_geometry = geometry[new_indices]

            ordered_rank = rank[np.array(new_indices[1:])-1]

            ordered_atoms = elements[new_indices]

            return ordered_geometry,ordered_atoms, ordered_rank

        else:

            return geometry, elements, rank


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
            self._geometry, self.atoms).write_zmatrix()

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        ideal_angles = [min(ideal_geometries[self.geometry_class]["angles"], key=lambda x:abs(
            x-angle)) for angle in actual_angles]

        ideal_dihedrals = [min(ideal_geometries[self.geometry_class]["dihedral"], key=lambda x:abs(
            x-angle)) for angle in actual_dihedrals]

        idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.rank,
                                                 angles_idx, ideal_angles, dihedrals_idx, ideal_dihedrals).write_xyz()

        return idealized_geometry

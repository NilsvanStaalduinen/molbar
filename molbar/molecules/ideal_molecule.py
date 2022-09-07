import os
import json
import numpy as np
from molbar.coordinates.zmatrix import Geometry_in_ZMatrix
from molbar.coordinates.xyz import Geometry_in_XYZ
from molbar.coordinates.vector import Vector

class Ideal_Molecule:
    """
    A class to idealize a local molecular object according to VSEPR.

    Methods:
    order_geometry(self, geometry: np.ndarray, elements: np.ndarray, rank: np.ndarray): Reordering the geometry input so that subsequent vectors are linearly independent.
            Reordering list of priorities as well as list of elements in the same order. -> np.ndarray  
    idealize_geometry() : Transforms the input geometry to a geometry with ideal angles and dihedrals. -> np.ndarray
    idealize_geometry_different_substituents(): Transforms the input geometry to a geometry with ideal angles and dihedrals, if not all substituents are equivalent such in a t-shaped, seesaw, trigonal-pyramidal and pentagonal-bipyramidal structure. -> np.ndarray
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

        if self.geometry_class in ["octahedral", "square_planar", "square_pyramidal"]:

            self._geometry, self.atoms, self.rank = self.order_geometry(geometry, atoms, rank)

        else:

            self._geometry = geometry
            
            self.atoms = atoms

            self.rank = rank

        if geometry_class not in ["trigonal_bipyramidal", "seesaw", "t_shaped", "pentagonal_bipyramidal"]:

            self.ideal_geometry = self.idealize_geometry()

            self.final_atoms = self.atoms

            self.final_rank = self.rank

        else:

            self.ideal_geometry, self.final_atoms, self.final_rank = self.idealize_geometry_different_substituents()

    def order_geometry(self, geometry: np.ndarray, elements: np.ndarray, rank: np.ndarray) -> np.ndarray:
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

            return ordered_geometry, ordered_atoms, ordered_rank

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

    def idealize_geometry_different_substituents(self) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals, if not all substituents are equivalent such in a t-shaped, seesaw, trigonal-pyramidal and pentagonal-bipyramidal structure.

        Args:
            geometry (np.ndarray): cartesian coordinates of local molecule.
            rank_of_local_atoms (list): rank for the groups around center atom.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """

        self._geometry = self._geometry - self._geometry[0]

        parallel_atoms = self.get_opposite_atoms()

        orthogonal_atoms = list(set(range(self._natoms)) - set(parallel_atoms))

        order = np.concatenate([orthogonal_atoms, parallel_atoms])

        with open("/Users/nilsvanstaalduinen/molbar/molbar/molecules/ideal_geometries/ideal_geometries.json") as json_file:

            ideal_geometries = json.load(json_file)

        _, distance_idx, actual_angles, angles_idx, actual_dihedrals, dihedrals_idx = Geometry_in_XYZ(
            self._geometry[order], self.atoms[order]).write_zmatrix()

        mapped_ideal_angles_orthogonal = [min(ideal_geometries[self.geometry_class]["ideal_angles_orthogonal"], key=lambda x:abs(
            x-angle)) for angle in actual_angles[:-2]]

        mapped_ideal_angles_parallel = [min(ideal_geometries[self.geometry_class]["ideal_angles_parallel"], key=lambda x:abs(
            x-angle)) for angle in actual_angles[-2:]]

        ideal_angles = np.concatenate(
            [mapped_ideal_angles_orthogonal, mapped_ideal_angles_parallel])

        mapped_ideal_dihedrals_orthogonal = [min(ideal_geometries[self.geometry_class]["ideal_dihedral_orthogonal"], key=lambda x:abs(
            x-angle)) for angle in actual_dihedrals[:-2]]

        mapped_ideal_dihedrals_parallel = [min(ideal_geometries[self.geometry_class]["ideal_dihedral_parallel"], key=lambda x:abs(
            x-angle)) for angle in actual_dihedrals[-2:]]

        ideal_dihedrals = np.concatenate(
            [mapped_ideal_dihedrals_orthogonal, mapped_ideal_dihedrals_parallel])

        idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.rank[order[1:]-1],
                                                 angles_idx, ideal_angles, dihedrals_idx, ideal_dihedrals).write_xyz()

        return idealized_geometry, self.atoms[order], self.rank[order[1:]-1]

    def get_opposite_atoms(self):
        """
        Returns the atom pair most likely of all to form a 180° angle with the central atom.

        Returns:
            np.ndarray: atom pair that most likely of all to form a 180° angle with the central atom.

        """

        all_angles = []

        all_pairs = []

        for i in range(1, self._natoms):
            for j in range(1, self._natoms):

                if j > i:

                    all_angles.append(
                        180.0-Vector(self._geometry[i], self._geometry[0], self._geometry[j]).calculate_angle())

                    all_pairs.append([i, j])

        return all_pairs[np.argmin(all_angles)]

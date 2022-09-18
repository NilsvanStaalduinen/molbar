import os
import json
import numpy as np
from molbar.coordinates.zmatrix import Geometry_in_ZMatrix
from molbar.coordinates.xyz import Geometry_in_XYZ
from molbar.coordinates.vector import Vector
from scipy.optimize import linear_sum_assignment

minor_group_length = {
 'bent': 0,
 'epoxide': 0,
 'linear_cn1': 0,
 'linear_cn2': 0,
 'octahedral': 0,
 'pentagonal_bipyramidal': 2,
 'seesaw': 2,
 'square_planar': 0,
 'square_pyramidal': 4,
 't_shaped': 2,
 'tetrahedral': 0,
 'trigonal_planar': 0,
 'trigonal_pyramidal': 0,
 'trigonal_bipyramidal': 2
}

class Ideal_Molecule:
    """
    A class to idealize a local molecular object according to VSEPR.

    Methods:
    order_geometry(): Reordering the geometry input so that subsequent vectors are linearly independent.
            Reordering list of priorities as well as list of elements in the same order. -> tuple  
    idealize_geometry(): Transforms the input geometry to a geometry with ideal angles and dihedrals. -> np.ndarray
    cost_cuntion(acutal_dihedral_combination, comparison): Calculates the cost function as the absolute difference between a given actual and and a given ideal angle/dihedral combination.
    

    """

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, geometry_class: str, rank: np.ndarray, idealize=True) -> None:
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

        self._geometry = geometry - geometry[0]
             
        self.atoms = atoms

        self.rank = rank

        self.return_code = 0

        self.ordered_geometry, self.ordered_atoms, self.ordered_rank = self.order_geometry()

        #if self.geometry_class == "octahedral":

        #    print(self.ordered_rank)

        #    Geometry_in_XYZ(self.ordered_geometry, self.ordered_atoms, "octahedral").write_xyz_file("/Users/nilsvanstaalduinen/misc/molbar_dev/tmqm/results/permutation1/test/ordered.xyz")

        if (idealize == True) & (self.return_code == 0):

            self.ideal_geometry = self.idealize_geometry()

        else:
            self.ideal_geometry = self.ordered_geometry



    def order_geometry(self) -> tuple:

        """
        Reordering the geometry input so that subsequent vectors are linearly independent.
        Reordering list of priorities as well as list of elements in the same order. -> tuple 

        Returns:
            np.ndarray: ordered geometry as cartesian coordinates.
            np.ndarray: ordered atoms in same order as geometry.
            np.ndarray: ordered rank in same order as geometry.
        """

        if self.geometry_class in ["t_shaped", "trigonal_bipyramidal", "seesaw", "pentagonal_bipyramidal", "epoxide"]:

            opposite_pairs = self.get_opposite_atoms(k=1)


        elif self.geometry_class in ["square_pyramidal", "square_planar"]:

            opposite_pairs = self.get_opposite_atoms(k=2)


        elif self.geometry_class in ["octahedral"]:

            opposite_pairs = self.get_opposite_atoms(k=3)

        else:

            return self._geometry, self.atoms, self.rank

        if self.return_code == 1:

            return self._geometry, self.atoms, self.rank

        other_atoms = list(set(range(1, self._natoms)) - set(opposite_pairs.flatten()))

        order = np.concatenate([[0], other_atoms, opposite_pairs[:,0],opposite_pairs[:,1]]).astype(int)

        return self._geometry[order], self.atoms[order], self.rank[(order[1:]-1)]

    
    def idealize_geometry(self) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        _, distance_idx, actual_angles, angles_idx, actual_dihedrals, dihedrals_idx = Geometry_in_XYZ(
            self.ordered_geometry, self.ordered_atoms, geometry_class=self.geometry_class).write_zmatrix()

        if self.geometry_class in ["linear_cn1"]:

            idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.ordered_rank,
                                                 angles_idx, [], dihedrals_idx, []).write_xyz()

            return idealized_geometry

        else:

            if self.geometry_class in ["octahedral", "square_planar"]:

                mapped_angles = [min(ideal_geometries[self.geometry_class]["angles"], key=lambda x:abs(
                    x-angle)) for angle in actual_angles]

                mapped_dihedrals = [min(ideal_geometries[self.geometry_class]["dihedrals"], key=lambda x:abs(
                    x-angle)) for angle in actual_dihedrals]

                idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.ordered_rank,
                                                        angles_idx, mapped_angles, dihedrals_idx, mapped_dihedrals).write_xyz()

                return idealized_geometry


            first_angle = ideal_geometries[self.geometry_class]["first_angle"]

            mapped_angles = [min(first_angle, key=lambda x:abs(
                x-actual_angles[0]))]

            if self.geometry_class in ["bent", "linear_cn2"]:

                idealized_geometry = Geometry_in_ZMatrix(self.atoms, distance_idx, self.ordered_rank,
                                                    angles_idx, mapped_angles, dihedrals_idx, []).write_xyz() 

                return idealized_geometry

            else:
        
                major_ideal_combinations = ideal_geometries[self.geometry_class]["major_angle_dihedral_combinations"]

                minor_ideal_combinations = ideal_geometries[self.geometry_class]["minor_angle_dihedral_combinations"]
                
                n_minor = minor_group_length[self.geometry_class]

                mapped_dihedrals = []

                actual_combinations = [(actual_angles[i+1], actual_dihedrals[i]) for i in range(len(actual_dihedrals))]

                if n_minor != 0:

                    major_combinations = actual_combinations[:-n_minor]

                    minor_combinations = actual_combinations[-n_minor:]

                else:

                    major_combinations = actual_combinations

                    minor_combinations = []

                dm_major = np.asarray([[self.cost_function(real_combination, ideal_combination) for ideal_combination in major_ideal_combinations] for real_combination in major_combinations])

                if len(dm_major) > 0:

                    _, col_ind_major = linear_sum_assignment(dm_major)

                    major_mapped_combinations =  np.array(major_ideal_combinations)[col_ind_major]

                    mapped_angles.extend(major_mapped_combinations[:,0].tolist())

                    mapped_dihedrals.extend(major_mapped_combinations[:,1].tolist())

                dm_minor = np.asarray([[self.cost_function(real_combination, ideal_combination) for ideal_combination in minor_ideal_combinations] for real_combination in minor_combinations])

                if len(dm_minor) > 0:
                    
                    _, col_ind_minor = linear_sum_assignment(dm_minor)

                    minor_mapped_combination =  np.array(minor_ideal_combinations)[col_ind_minor]

                    mapped_angles.extend(minor_mapped_combination[:,0].tolist())

                    mapped_dihedrals.extend(minor_mapped_combination[:,1].tolist())

                idealized_geometry = Geometry_in_ZMatrix(self.ordered_atoms, distance_idx, self.ordered_rank,
                                                        angles_idx, mapped_angles, dihedrals_idx, mapped_dihedrals).write_xyz()
       
                return idealized_geometry 


    def get_opposite_atoms(self,k=1):
        """
        Returns the k most likely atom pairs of all to form a 180° angle with the central atom.

        Returns:
            np.ndarray: k atom pairs that most likely of all to form a 180° angle with the central atom.

        """

        all_angles = []

        all_pairs = []

        for i in range(1, self._natoms):
            for j in range(1, self._natoms):

                if j > i:

                    all_angles.append(180.0 - Vector(self._geometry[[i,0,j]]).calculate_angle())

                    all_pairs.append([i, j])

        idx = np.argpartition(all_angles, k)
        
        most_likely_orthogonal_pairs = np.array(all_pairs)[idx[:k]]

        if len(set(most_likely_orthogonal_pairs.flatten())) == len(most_likely_orthogonal_pairs.flatten()):

            return most_likely_orthogonal_pairs

        else:

            self.return_code = 1

            return []


         

    def cost_function(self, angle_dihedral_combination, comparison):
        """
        Calculates the cost function as the absolute difference between a given actual and and a given ideal angle/dihedral combination.
        
        Args:
            angle_dihedral_combination (tuple): determined (angle, dihedral)
            comparison (tuple): ideal (angle, dihedral)

        Returns:
            np.ndarray: k atom pairs that most likely of all to form a 180° angle with the central atom.

        """

        return np.sqrt(((angle_dihedral_combination[0]-comparison[0])**2 + (angle_dihedral_combination[1]-comparison[1])**2).sum())

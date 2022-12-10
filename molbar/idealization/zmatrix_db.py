import os
import json
import numpy as np
from molbar.helper.zmatrix import Geometry_in_ZMatrix
from molbar.helper.xyz import Geometry_in_XYZ
from molbar.helper.vector import Vector
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import itertools

class ZsortDB:

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, atomic_indices: list, graph: dict, geometry_classes: list) -> None:

        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            self._ideal_geometries = json.load(json_file)

        self._natoms = n_atoms

        self._geometry = geometry

        self._atomic_indices = atomic_indices
        
        self._graph = graph
             
        self._atoms = atoms

        self._geometry_classes = geometry_classes

        self.ideal_angles= self.get_ideal_zmatrix_values()

        self.order = self.zsort()

        self.distances, self.angles, self.dihedrals = self.get_zmat()

    def get_ideal_zmatrix_values(self):

        ideal_angles1 = self.get_angle_dihedrals(self._geometry_classes[0])

        ideal_angles2 = self.get_angle_dihedrals(self._geometry_classes[1])

        return [ideal_angles1, ideal_angles2]

    def get_angle_dihedrals(self, geometry_class):

        ideal_angles_dihedrals = self._ideal_geometries[geometry_class]

        ideal_angles = ideal_angles_dihedrals["first_angle"]

        for combination in ideal_angles_dihedrals["major_angle_dihedral_combinations"]:

            ideal_angles.append(combination[0])

        for combination in ideal_angles_dihedrals["minor_angle_dihedral_combinations"]:

            ideal_angles.append(combination[0])

        return list(set(ideal_angles))

    def zsort(self):

        core_atom1 = self._atomic_indices[0]

        core_atom2 = self._atomic_indices[1]

        adjacent_atoms1 = [atom for atom in self._graph[core_atom1] if (atom in self._atomic_indices) & (atom != core_atom2)]

        adjacent_atoms2 = [atom for atom in self._graph[core_atom2] if (atom in self._atomic_indices) & (atom != core_atom1)]

        if (len(adjacent_atoms1) == 2) &  (len(adjacent_atoms2) == 2):

            order = [core_atom1, core_atom2, adjacent_atoms1[0], adjacent_atoms2[0], adjacent_atoms1[1], adjacent_atoms2[1]]

        elif (len(adjacent_atoms1) == 2) &  (len(adjacent_atoms2) == 1):

            order = [core_atom1, core_atom2, adjacent_atoms1[0], adjacent_atoms2[0], adjacent_atoms1[1]]

        elif (len(adjacent_atoms1) == 1) &  (len(adjacent_atoms2) == 2):

            order = [core_atom2, core_atom1, adjacent_atoms2[0], adjacent_atoms1[0], adjacent_atoms2[1]]
        
        elif (len(adjacent_atoms1) == 1) &  (len(adjacent_atoms2) == 1):

            order = [core_atom1, core_atom2, adjacent_atoms1[0], adjacent_atoms2[0]]
   
        return order

    def get_zmat(self):

        core_distance = self.get_ideal_distance(0,1)

        first_adjacent_distance = self.get_ideal_distance(0,2)

        first_adjacent_angle = self.get_ideal_angle(2,0,1)

        distances = [core_distance, first_adjacent_distance]

        angles = [first_adjacent_angle]

        dihedrals = []

        for i in range(3, self._natoms):

            if (i+2) % 2 == 0:

                distances.append(self.get_ideal_distance(i, 0))

                angles.append(self.get_ideal_angle(i, 0, 1))

                dihedrals.append(self.get_ideal_dihedral(i, 0, 1, i-1))

            else:

                distances.append(self.get_ideal_distance(i, 1))

                angles.append(self.get_ideal_angle(i, 1, 0))

                dihedrals.append(self.get_ideal_dihedral(i, 1, 0, i-1))

        return distances, angles, dihedrals

    def return_ideal_geometry(self):

        geometry = np.zeros((self._natoms, 3))

        for i in range(1, self._natoms):

            if i == 1:

                geometry[1] = [self.distances[0], 0, 0]

            if i == 2:

                r_i = self.distances[1]

                theta_ijk = self.angles[0] * np.pi / 180.0

                x_i = r_i * np.cos(theta_ijk)

                y_i = r_i * np.sin(theta_ijk)

                v_k = geometry[1]

                if v_k[0] < 0:

                    x_i = - x_i
                    y_i = - y_i

                geometry[2] += [x_i, y_i, 0.0]

            if i >= 3:

                if i % 2 == 0:

                    k = 1

                    j = 0
                
                else:

                    k = 0

                    j = 1

                l = i - 1

                r_i = self.distances[i-1]

                theta_ijk = (180.0-self.angles[i-2]) * np.pi / 180.0

                x_i = r_i * np.cos(theta_ijk) + geometry[j][0] - geometry[k][0]

                y_i = r_i * np.sin(theta_ijk)

                if (geometry[l][1] > 0.0) & (self.dihedrals[i-3] == 180.0):

                    y_i = -np.abs(y_i)

                elif (geometry[l][1] < 0.0) & (self.dihedrals[i-3] == 180.0):

                    y_i = np.abs(y_i)

                elif (geometry[l][1] > 0.0) & (self.dihedrals[i-3] == 0.0):

                    y_i = np.abs(y_i)

                elif (geometry[l][1] < 0.0) & (self.dihedrals[i-3] == 0.0):

                    y_i = -np.abs(y_i)

                geometry[i] += [x_i, y_i, 0.0]

        return [geometry[self._atomic_indices.index(self.order[j])] for j in range(self._natoms)]

    
    def get_ideal_distance(self, i, j):

        ith_index = self._atomic_indices.index(self.order[i])

        jth_index = self._atomic_indices.index(self.order[j])

        element_a = self._atoms[ith_index]

        element_b = self._atoms[jth_index]
        
        distance = self.covalent_radii[element_a] + self.covalent_radii[element_b]

        return distance

    def get_ideal_angle(self, i, j, k):

        ith_index = self._atomic_indices.index(self.order[i])

        jth_index = self._atomic_indices.index(self.order[j])

        kth_index = self._atomic_indices.index(self.order[k])

        real_angle = Vector(self._geometry[[ith_index, jth_index, kth_index]]).calculate_angle()

        deviations = {angle: np.abs(angle - real_angle) for angle in self.ideal_angles[jth_index]}

        ith_ideal_angle = min(deviations, key=deviations.get)

        return ith_ideal_angle

    def get_ideal_dihedral(self, i, j, k ,l):

        ith_index = self._atomic_indices.index(self.order[i])

        jth_index = self._atomic_indices.index(self.order[j])

        kth_index = self._atomic_indices.index(self.order[k])

        lth_index = self._atomic_indices.index(self.order[l])

        real_dihedral = Vector(self._geometry[[ith_index, jth_index, kth_index, lth_index]]).calculate_dihedral()

        if (np.abs(real_dihedral) < 45.0) | (np.abs(real_dihedral) > 135.0):

            deviations = {dihedral: np.abs(dihedral - real_dihedral) for dihedral in [0.0, 180, -180.0]}

            ith_ideal_dihedral = min(deviations, key=deviations.get)

            return ith_ideal_dihedral

        else:

            return np.nan

        






        
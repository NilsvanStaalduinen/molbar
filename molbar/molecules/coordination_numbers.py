from ast import Break
import numpy as np
import os
import json
from molbar.coordinates.vector import Vector
from molbar.coordinates.xyz import Geometry_in_XYZ
from ase import Atoms
from dscribe.descriptors import SOAP

metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
                   "Tl", "PB","Bi","Po","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf",
                   "Db", "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Uut","Fl","Lv"}

class Coordination:
    """
    A class to represent the coordination of atoms in a molecule.

    Args:
        _coordination_geometry (np.ndarray): cartesian coordinates of the molecule
        _coordination_elements (np.ndarray): chemical elements of the atoms in the molecule
        _coordination_number_of_atoms (np.ndarray): number of atoms in the molecule

    Methods:
        calculate_coordination_number_matrix(): Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.
        calculate_coordination_number_between_two_atoms(): Calculates the coordination number between ith and all other atoms.
        coordination(i: int, j: int, a=16, integer=True)
    """

    def __init__(self, coordination_geometry, coordination_elements) -> None:
        """
        Constructs all the necessary attributes for the coordination object.

        Args:
            coordination_geometry (np.ndarray): cartesian coordinates of the molecule
            coordination_elements (np.ndarray): chemical elements of the atoms in the molecule
        """

        self._coordination_geometry = coordination_geometry

        self._coordination_elements = coordination_elements

        self._n_atoms = len(coordination_elements)

        with open(os.path.join(os.path.dirname(__file__), 'covalent_radii', 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        with open(os.path.join(os.path.dirname(__file__), 'covalent_radii', 'scaling_radii.json')) as json_file:

            self.scaling_radii = json.load(json_file)

    def calculate_coordination_number_matrix(self) -> np.ndarray:
        """
        Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """

        matrix = np.array([self.calculate_coordination_number_between_two_atoms(
            i) for i in range(self._n_atoms)])

        matrix_int = np.around(matrix)

        refined_matrix = self.refine_coordination(matrix_int)

        return refined_matrix

    def refine_coordination(self, cn_matrix) -> np.ndarray:

        matrix = cn_matrix.copy()

        metall_indices = [i for i, element in zip(range(len(self._coordination_elements)), self._coordination_elements) if element in metall_elements]

        for index in metall_indices:

            print(index)

            initial_scaling = self.scaling_radii[self._coordination_elements[index]]

            initial_coordination = np.argwhere(cn_matrix[index]==1).flatten()

            initial_geometry = self._coordination_geometry[np.concatenate(([index], initial_coordination))] 

            initial_elements = self._coordination_elements[np.concatenate(([index], initial_coordination))]

            n_coordination = len(initial_coordination)
            
            initial_soap = self.get_soap(initial_geometry, initial_elements)

            final_coordination = initial_coordination.copy()

            if initial_soap == 1:

                for scale in np.linspace(initial_scaling, 0.9*initial_scaling, 10):

                    updated_coordination = [self.metall_coordination(index, j, scale) for j in initial_coordination]

                    updated_coordination = [x for x in updated_coordination if x != None]

                    new_n_coordination =  len(updated_coordination)

                    if new_n_coordination < n_coordination:

                        n_coordination = new_n_coordination

                        updated_geometry = self._coordination_geometry[np.concatenate(([index], updated_coordination))]

                        updated_elements = self._coordination_elements[np.concatenate(([index], updated_coordination))]

                        if self.get_soap(updated_geometry, updated_elements) != 1:

                            final_coordination = updated_coordination.copy()

                            break

            matrix[index, :] = 0

            matrix[:, index] = 0

            for partner in final_coordination:

                matrix[index, partner] = 1

                matrix[partner, index] = 1

        return matrix

    def get_soap(self, geometry, coordinating_elements):

        n_atoms = len(geometry)

        rescaled_geometry = Geometry_in_XYZ(geometry, coordinating_elements).rescale_bonds()

        soap_desc = SOAP(species=["C", "H"], rcut=2,
                             nmax=5, lmax=4, crossover=False)

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'soap_ideal_geometry.json')) as json_file:

                        ideal_soap = json.load(json_file)

        element_dummies = ["H"] * n_atoms

        element_dummies[0] = "C"

        molecule = Atoms("".join(element_dummies), rescaled_geometry)

        soap = soap_desc.create(molecule, positions=[0])[0]

        comparison_to_soaps = {key: Vector(soap/np.linalg.norm(soap), ideal_soap[key]["soap"]/np.linalg.norm(ideal_soap[key]["soap"]) ).calculate_distance(
                   ) for key in ideal_soap if int(len(ideal_soap[key]["geometry"])/3) == n_atoms}

        if len(comparison_to_soaps) > 0:

            best_fit = min(comparison_to_soaps, key=comparison_to_soaps.get)

            print(best_fit, coordinating_elements)

            soap = comparison_to_soaps[best_fit]

            print(soap)

            if soap < 0.05:

                return comparison_to_soaps[best_fit]

            else:
                return 1

        else:

            return 1
            

    def calculate_coordination_number_between_two_atoms(self, i: int) -> list:
        """
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.
        """

        coordination_numbers_from_i = [self.coordination(
            i, j) if i != j else 0 for j in range(self._n_atoms)]

        return coordination_numbers_from_i

    def calculate_bond_order_matrix(self) -> None:
        """
        NOT USED.
        Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """

        return np.array([self.calculate_bond_order_between_two_atoms(i) for i in range(self._n_atoms)])

    def calculate_bond_order_between_two_atoms(self, i: int) -> list:
        """
        NOT USED.
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.

        """

        a1 = 4/3

        a2 = 0.925

        a3 = 0.8

        bond_order_from_i = [(self.coordination(i, j, a1) + self.coordination(i, j, a2) +
                              self.coordination(i, j, a3)) if i != j else 0 for j in range(self._n_atoms)]

        return bond_order_from_i

    def coordination(self, i: int, j: int) -> float:
        """
        Calculates wether two atoms coordinate.

        Args:
            i (int): atomic index of ith atom
            j (int): atomic index of jth atom

        Returns:
            float: sigmoid function between two atoms based on dispersion correction function, int or float
        """

        r_cov_i = self.covalent_radii[self._coordination_elements[i]]

        r_cov_j = self.covalent_radii[self._coordination_elements[j]]

        scaling_i = self.scaling_radii[self._coordination_elements[i]]

        scaling_j = self.scaling_radii[self._coordination_elements[j]]

        r_cov_ij = scaling_i*r_cov_i + scaling_j*r_cov_j

        r_ij = Vector(
            self._coordination_geometry[i], self._coordination_geometry[j]).calculate_distance()

        if r_ij <= 4/3*r_cov_ij:

            cn = 1

        else:
            cn = 0

        return cn



    def metall_coordination(self, i: int, j: int, scale_i) -> float:
        """
        Calculates wether two atoms coordinate.

        Args:
            i (int): atomic index of ith atom
            j (int): atomic index of jth atom

        Returns:
            float: sigmoid function between two atoms based on dispersion correction function, int or float
        """

        r_cov_i = self.covalent_radii[self._coordination_elements[i]]

        r_cov_j = self.covalent_radii[self._coordination_elements[j]]

        scaling_i = scale_i

        scaling_j = self.scaling_radii[self._coordination_elements[j]]

        r_cov_ij = scaling_i*r_cov_i + scaling_j*r_cov_j

        r_ij = Vector(
            self._coordination_geometry[i], self._coordination_geometry[j]).calculate_distance()

        if r_ij <= 4/3*r_cov_ij:

            return j



import numpy as np
from geometrical_object.vector import Vector

#Covalent radius r0 for each element
r0 = {  'X': 0.4, 'H': 0.32, 'D': 0.32, 'He': 0.46, 
        'Li': 1.20, 'Be': 0.94, 'B': 0.77, 'C': 0.75, 'N': 0.71, 'O': 0.63, 'F': 0.64, 'Ne': 0.67,
        'Na': 1.40, 'Mg': 1.25, 'Al': 1.13, 'Si': 1.04, 'P': 1.10, 'S': 1.02, 'Cl': 0.99, 'Ar': 0.96,
        'K': 1.76, 'Ca': 1.54, 'Sc': 1.48, 'Ti': 1.36, 'V': 1.34, 'Cr': 1.22, 'Mn': 1.19, 'Fe': 1.16, 'Co': 1.11, 'Ni': 1.10, 'Cu': 1.12, 'Zn': 1.18, 'Ga': 1.24, 'Ge': 1.21, 'As': 1.21, 'Se': 1.16, 'Br': 1.14, 'Kr': 1.17,
        'Rb': 2.10, 'Sr': 1.85, 'Y': 1.63, 'Zr': 1.54, 'Nb': 1.47, 'Mo': 1.38, 'Tc': 1.28, 'Ru': 1.25, 'Rh': 1.25, 'Pd': 1.20, 'Ag': 1.28, 'Cd': 1.36, 'In': 1.42, 'Sn': 1.40, 'Sb': 1.40, 'Te': 1.36, 'I':  1.33, 'Xe': 1.31,
        'Cs': 2.32, 'Ba': 1.96, 
        'La': 1.80, 'Ce': 1.63, 'Pr': 1.76, 'Nd': 1.74, 'Pm': 1.73, 'Sm': 1.72, 'Eu': 1.68, 'Gd': 1.69,'Tb': 1.68, 'Dy': 1.67, 'Ho': 1.66, 'Er': 1.65, 'Tm': 1.64, 'Yb': 1.70, 'Lu': 1.62, 
        'Hf': 1.52, 'Ta': 1.46, 'W': 1.37, 'Re': 1.31, 'Os': 1.29, 'Ir': 1.22, 'Pt': 1.23, 'Au': 1.24, 'Hg': 1.33, 'Tl': 1.44, 'Pb': 1.44, 'Bi': 1.51, 'Po': 1.45, 'At': 1.47, 'Rn': 1.42, 
        'Fr': 2.23, 'Ra': 2.01, 
        'Ac': 1.86, 'Th': 1.75, 'Pa': 1.69, 'U': 1.70, 'Np': 1.71, 'Pu': 1.72, 'Am': 1.66, 'Cm': 1.66, 'Bk': 1.68, 'Cf': 1.68, 'Es': 1.65, 'Fm': 1.67, 'Md': 1.73, 'No': 1.76, 'Lr': 1.61,
        'Rf': 1.57, 'Db': 1.49, 'Sg': 1.43, 'Bh': 1.41, 'Hs': 1.34, 'Mt': 1.29, 'Ds': 1.21, 'Rg': 1.21, 'Cn': 1.22, 'Nh': 1.36, 'Fl': 1.43, 'Mc': 1.62, 'Lv': 1.75, 'Ts': 1.65, 'Og': 1.57}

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
        sigmoid_function(i: int, j: int, a=16, integer=True)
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

        self._coordination_number_of_atoms = len(coordination_elements)

    def calculate_coordination_number_matrix(self) -> None:
        """
        Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.
        Does not allow hydrogen bonds. 

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """

        matrix = np.array([self.calculate_coordination_number_between_two_atoms(
            i) for i in range(self._coordination_number_of_atoms)])

        matrix_int = np.around(matrix)

        for i in range(self._coordination_number_of_atoms):

            if self._coordination_elements[i] == "H":

                max = np.argmax(matrix[i])

                for j in range(len(matrix[i])):

                    if matrix_int[i, j] == 1:

                        if j != max:

                            matrix_int[i, j] = 0

                            matrix_int[j, i] = 0

        return matrix_int

    def calculate_coordination_number_between_two_atoms(self, i: int) -> list:
        """
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.
        """

        coordination_numbers_from_i = [self.sigmoid_function(
            i, j) if i != j else 0 for j in range(self._coordination_number_of_atoms)]

        return coordination_numbers_from_i

    def calculate_bond_order_matrix(self) -> None:
        """
        Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """

        return np.array([self.calculate_bond_order_between_two_atoms(i) for i in range(self._coordination_number_of_atoms)])

    def calculate_bond_order_between_two_atoms(self, i: int) -> list:
        """
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.

        """

        a1 = 4/3

        a2 = 0.925

        a3 = 0.8

        bond_order_from_i = [(self.sigmoid_function(i, j, a1) + self.sigmoid_function(i, j, a2) +
                              self.sigmoid_function(i, j, a3)) if i != j else 0 for j in range(self._coordination_number_of_atoms)]

        return bond_order_from_i

    def sigmoid_function(self, i: int, j: int, a=4/3) -> float:
        """
        Calculates the sigmoid function between two atoms for coordination number.

        Args:
            i (int): atomic index of ith atom
            j (int): atomic index of jth atom
            a (int, optional): parameter from original publication. Defaults to 16.
            integer (bool, optional): if return value should be int or not. Defaults to True.

        Returns:
            float: sigmoid function between two atoms based on dispersion correction function, int or float
        """

        scaling = 0.9

        r_cov_i = r0[self._coordination_elements[i]]

        r_cov_j = r0[self._coordination_elements[j]]

        r_ij = Vector(
            self._coordination_geometry[i], self._coordination_geometry[j]).calculate_distance()

        exponent = -16*(a*(scaling*r_cov_i+scaling*r_cov_j)/r_ij-1)

        return round(1/(1+np.exp(exponent)))

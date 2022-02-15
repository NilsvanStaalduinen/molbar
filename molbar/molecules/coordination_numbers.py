import numpy as np
from geometrical_object.vector import Vector

covalent_radii_per_element = {

        "X": 0.4, "H": 0.32, "D": 0.32, "He": 0.46, 
        "Li": 1.20, "Be": 0.94, "B": 0.77, "C": 0.75, "N": 0.71, "O": 0.63, "F": 0.64,"Ne": 0.67,
        "Na": 1.40, "Mg": 1.25, "Al": 1.13, "Si": 1.04, "P": 1.10, "S": 1.02, "Cl": 0.99, "Ar": 0.96, 
        "K": 1.76, "Ca": 1.54, "Br": 1.14, "I": 1.33
        
        }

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

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """        

        return np.array([self.calculate_coordination_number_between_two_atoms(i) for i in range(self._coordination_number_of_atoms)])

    def calculate_coordination_number_between_two_atoms(self, i: int) -> list:
        """
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.
        """        

        coordination_numbers_from_i  = [self.sigmoid_function(i, j) if i != j else 0 for j in range(self._coordination_number_of_atoms)]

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

        bond_order_from_i  = [(self.sigmoid_function(i, j, a1) + self.sigmoid_function(i, j, a2) + self.sigmoid_function(i, j, a3)) if i != j else 0 for j in range(self._coordination_number_of_atoms)]

        return bond_order_from_i


    def sigmoid_function(self, i: int, j: int, a=4/3, integer=True) -> float:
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

        r_cov_i = covalent_radii_per_element[self._coordination_elements[i]]

        r_cov_j = covalent_radii_per_element[self._coordination_elements[j]]

        r_ij = Vector(self._coordination_geometry[i], self._coordination_geometry[j]).calculate_distance()

        exponent = -16*(a*(r_cov_i+r_cov_j)/r_ij-1)

        if integer == True:

            return round(1/(1+np.exp(exponent)))

        else:

            return 1/(1+np.exp(exponent))  

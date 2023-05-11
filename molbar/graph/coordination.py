import numpy as np
from molbar.helper.vector import Vector
from molbar.data.parameter import Parameter

class Coordination:

    def __init__(self, n_atoms = None, geometry = None, atoms = None) -> None:

        if not hasattr(self, "n_atoms"):

            self.n_atoms = n_atoms

        if not hasattr(self, "geometry"):

            self.geometry = geometry
        
        if not hasattr(self, "atoms"):

            self.atoms = atoms
        

    def classify_coordination(self):
        """
        Classifies the coordination of each atom in the molecule.
        """

        self.covalent_radii = Parameter().get_covalent_radii()

        # Calculates the coordination number matrix
        self.cn_matrix = self._calculate_coordination_number_matrix()

        # Calculates the coordination number of each atom
        self.coordination_number = np.sum(self.cn_matrix, axis=1)

        # Calculates the ideal bond lengths
        self._get_bond_constraints()

        del self.covalent_radii

    def _get_bond_constraints(self):
        """
        Gets the ideal bond lengths for each bond in the molecule.
        """

        if hasattr(self, "bonds"):

            # Get the bonds from the connectivity matrix
            
            # and adds the bonds to the list of bonds (which might be already given by .inp file)
            bonds = [sorted(bond) for bond in np.argwhere(self.cn_matrix == 1).tolist() if (bond[1] > bond[0]) &  (any([True if (given_bond == bond) else False for given_bond in self.bonds]) != True)]

            self.bonds = self.bonds + bonds

        else:

            # Get the bonds from the connectivity matrix

            bonds = [sorted(bond) for bond in np.argwhere(self.cn_matrix == 1).tolist() if (bond[1] > bond[0])]

            self.bonds = bonds

        # Calculates the ideal bond lengths
        ideal_bonds = [self._get_bond_length(bond) for bond in bonds]

        # Adds the ideal bond lengths to the list of ideal bond lengths

        if hasattr(self, "ideal_bonds"):

            self.ideal_bonds = self.ideal_bonds + ideal_bonds
        
        else:
                
            self.ideal_bonds = ideal_bonds
    
    def _get_bond_length(self, bond: list) -> float:
        """
        Calculates the ideal bond length between two atoms.

        Args:
            bond (list): list of two atomic indices

        Returns:
            float:    ideal bond length
        """

        ith_atom = bond[0]

        jth_atom = bond[1]

        d0 = self.covalent_radii[self.atoms[ith_atom]] + self.covalent_radii[self.atoms[jth_atom]]

        return d0

    def _calculate_coordination_number_matrix(self) -> np.ndarray:
        """
        Calculates coordination number matrix, where each matrix element is the coordination number between atom i and j.

        Returns:
            np.ndarray: matrix representing the atoms that are bonded. 
        """

        matrix = np.array([self._calculate_coordination_number_between_two_atoms(
            i) for i in range(self.n_atoms)])

        matrix_int = np.around(matrix)

        # if external bond constraints are given, add them to the matrix
        if hasattr(self, "bonds"):
            
            for bond in self.bonds:
        
                    matrix_int[bond[0], bond[1]] = 1

                    matrix_int[bond[1], bond[0]] = 1

        return matrix_int
            

    def _calculate_coordination_number_between_two_atoms(self, i: int) -> list:
        """
        Calculates the coordination number between ith and all other atoms.

        Args:
            i (int): index of
             
               atom

        Returns:
            list: list of atomic indices that are bonded to ith atom.
        """

        coordination_numbers_from_i = [self._coordination(
            i, j) if i != j else 0 for j in range(self.n_atoms)]

        return coordination_numbers_from_i


    def _coordination(self, i: int, j: int) -> float:
        """
        Calculates wether two atoms coordinate.

        Args:
            i (int): atomic index of ith atom
            j (int): atomic index of jth atom

        Returns:
            float: sigmoid function between two atoms based on dispersion correction function, int or float
        """

        r_cov_i = self.covalent_radii[self.atoms[i]]

        r_cov_j = self.covalent_radii[self.atoms[j]]

        r_cov_ij = r_cov_i + r_cov_j

        r_ij = Vector(
            self.geometry[[i,j]]).calculate_distance()

        if r_ij <= 4/3*r_cov_ij:

            cn = 1

        else:
            cn = 0

        return cn


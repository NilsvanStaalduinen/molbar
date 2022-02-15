from operator import index
from tkinter import DoubleVar
from matplotlib.cbook import index_of
import numpy as np
from stereoisomerism.chirality import Chirality
from molecules.molecule import Molecule

class CisTransDoubleBond(Chirality):
    """
    Class that represents cis/trans chirality for double bond, class-based inheritance from Chirality object.

    Args:

        _double_bond (list): atomic indices that form a double bond.
        _indices (list): indices for cis/trans of double bond.

    """    

    def __init__(self, molecule_containing_double_bonds: Molecule) -> None:
        """
        Constructs all the necassary attributes for the CisTransDoubleBond object. 

        Args:
            molecule_containing_double_bonds (Molecule): molecule with double bonds to detect cis/trans for.
            double_bond (list): atomic indices for atoms that form a double bond.
        """                

        super().__init__(molecule_containing_double_bonds)

        isomer_indices =[0]*self._chiral_molecule.n_atoms

        for double_bond in self._chiral_molecule.double_bonds:

            isomer_indices.append(self.calculate_cistrans_double_bond_chirality(double_bond))

        index_of_atoms = [i for i in range(self._chiral_molecule.n_atoms, len(isomer_indices)) if isomer_indices[i] != 0]

        self.info = (np.array(isomer_indices), index_of_atoms)

    def calculate_cistrans_double_bond_chirality(self, double_bond:list) -> list:
        """
        Calculates the indices for double bond.

        Returns:
            list: indices for cis/trans.
        """

        indices = np.zeros(self._chiral_molecule.n_atoms)        

        i = double_bond[0]

        j = double_bond[1]
       
        if (self._chiral_molecule.atom_in_ring_for_double_bond(i) == False) or (self._chiral_molecule.atom_in_ring_for_double_bond(j) == False):

            bonded_to_ith = [x for x in self._chiral_molecule.graph[i] if (x != j)]

            bonded_to_jth = [x for x in self._chiral_molecule.graph[j] if (x != i)]

            if (all(np.array([self._chiral_molecule.elements[x] for x in bonded_to_ith]) == "O") == False) and all(np.array([self._chiral_molecule.elements[x] for x in bonded_to_jth]) == "O") == False:

                index = self.detect_cis_trans(double_bond, bonded_to_ith, bonded_to_jth)

            else:
                return 0
      
        else:
            return 0

        return index[0]






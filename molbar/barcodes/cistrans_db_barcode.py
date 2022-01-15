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

        isomer_indices = np.array([self.calculate_cistrans_double_bond_chirality(double_bond) for double_bond in self._chiral_molecule.double_bonds])

        index_of_atoms = np.array([[i for i in range(2) if double_bond[i] != 0] for double_bond in isomer_indices])

        self.info = (isomer_indices.sum(axis=0), index_of_atoms.flatten())

    def calculate_cistrans_double_bond_chirality(self, double_bond:list) -> list:
        """
        Calculates the indices for double bond.

        Returns:
            list: indices for cis/trans.
        """

        indices = np.zeros(self._chiral_molecule.n_atoms)        

        i = double_bond[0]

        j = double_bond[1]

        bonded_to_ith = [x for x in self._chiral_molecule.graph[i] if (self._chiral_molecule.atom_in_ring_for_double_bond(x) == False) and (x != j)]

        bonded_to_jth = [x for x in self._chiral_molecule.graph[j] if (self._chiral_molecule.atom_in_ring_for_double_bond(x) == False) and (x != i)]

        index, returned_rank = self.detect_cis_trans(double_bond, bonded_to_ith, bonded_to_jth, Return_Rank = True)

        masses = np.zeros(self._chiral_molecule.n_atoms)

        masses[i] = max(returned_rank[:2])

        masses[j] = max(returned_rank[2:])

        if index == 1:

            indices[i], indices[j] = 1, 1

        if index == -1:

            if np.argmax(returned_rank) < 2:

                indices[i], indices[j] = 1, -1

            else:

                indices[i], indices[j] = -1, 1

        return indices*masses






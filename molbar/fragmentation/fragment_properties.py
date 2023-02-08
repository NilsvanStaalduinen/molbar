import numpy as np
from scipy.stats import rankdata
from molbar.helper.rank import Rank
from molbar.exceptions.error import NoFragments

class FragProperties:

    def __init__(self) -> None:

        self.n_fragments = len(self.fragment_indices)

        if self.n_fragments == 0:

            raise NoFragments()

        self.fragment_cn_matrix = np.zeros((self.n_fragments,self.n_fragments))

        self.fragment_adjacent_atoms = []

        self.get_adjacent_atoms()

        self.get_fragment_cn_matrix()

        self.get_priorities_of_atoms_in_fragment()

        self.get_fragment_priorities()


    def get_priorities_of_atoms_in_fragment(self) -> list:
        """
        Prioritizes adjacent atoms of a fragment.

        Returns:
            list: priorities of atoms in a fragment.
        """

        masses = [[self.masses[atom] for atom in self.fragment_indices[i]] for i in range(self.n_fragments)]

        priorities = [list(rankdata([float(self.priorities[atom]) for atom in self.fragment_adjacent_atoms[i]], method="min", axis=0)) for i in range(self.n_fragments)]

        self.priorities_of_atoms_in_fragment = [p+m for p, m in zip(masses, priorities)] 

        #self.priorities_of_atoms_in_fragment = [list(rankdata(priorities_of_atoms_in_fragment, method="min", axis=0)) for priorities_of_atoms_in_fragment in priorities_of_atoms_in_fragments]

    def get_fragment_priorities(self) -> list:
        """
        Determines priorities of fragments.

        Returns:
            list: priorities of fragments
        """

        priorities_of_atoms_in_fragments = [
            list(sorted(self.priorities[atoms], reverse=True)) for atoms in self.fragment_indices]

        max_number_of_atoms_in_fragment = 0

        for j in range(len(priorities_of_atoms_in_fragments)):

            max_number_of_atoms_in_fragment = max(
                max_number_of_atoms_in_fragment, len(priorities_of_atoms_in_fragments[j]))

        filler = [0] * max_number_of_atoms_in_fragment

        equalized_priorities_of_atoms_in_fragments = [
            sublist[:max_number_of_atoms_in_fragment] + filler[len(sublist):] for sublist in priorities_of_atoms_in_fragments]
        
        self.fragment_priorities = Rank(equalized_priorities_of_atoms_in_fragments).priorities


    def get_adjacent_atoms(self):

        for fragment in self.fragment_indices:

            fragment_adjacent_atom = list(set([adjacent_atom for core_atom in fragment for adjacent_atom in self.graph[core_atom] if adjacent_atom not in fragment]))

            self.fragment_adjacent_atoms.append(fragment_adjacent_atom)

    def get_fragment_cn_matrix(self):

        for i, ith_core_atoms in enumerate(self.fragment_indices):

            for j, jth_core_atoms in enumerate(self.fragment_adjacent_atoms):

                if j > i:

                    intersection = list(
                        set(ith_core_atoms).intersection(jth_core_atoms))

                    if len(intersection) >= 1:

                        self.fragment_cn_matrix[i,j] += 1

                        self.fragment_cn_matrix[j,i] += 1




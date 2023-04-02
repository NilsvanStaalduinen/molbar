import numpy as np
from scipy.stats import rankdata
from molbar.helper.rank import Rank
from molbar.exceptions.error import NoFragments

class FragProperties:

    def define_fragment_properties(self):
        """
        Define properties for the fragments.

        Raises:
            NoFragments: If there are no fragments.
        """
        # Check if there are any fragments
        self.n_fragments = len(self.fragment_indices)
        if self.n_fragments == 0:
            raise NoFragments()

        # Initialize fragment properties
        self.fragment_cn_matrix = np.zeros((self.n_fragments, self.n_fragments))
        self.fragment_adjacent_atoms = []

        # Calculate adjacent atoms and coordination number matrices for fragments
        self.get_adjacent_atoms()

        self.get_fragment_cn_matrix()

        # Calculate priorities of atoms in each fragment
        self.get_priorities_of_atoms_in_fragment()

        # Calculate priority for each fragment
        self.get_fragment_priorities()


    def get_priorities_of_atoms_in_fragment(self) -> list:
        """
        Prioritizes adjacent atoms of a fragment by ranking their atomic priorities.

        Returns:
            list: Priorities of atoms in a fragment.
        """
        
        # Combine fragment indices and adjacent atoms for each fragment
        all_atoms = [self.fragment_indices[i] + self.fragment_adjacent_atoms[i] for i in range(self.n_fragments)]
        
        # Retrieve atomic priorities for each atom in each fragment
        prios = [self.priorities[atom] for atom in all_atoms] 
        
        # Rank atomic priorities for each fragment using the min method
        self.priorities_of_atoms_in_fragment = [list(rankdata(prio, method="min", axis=0)) for prio in prios]


    def get_fragment_priorities(self) -> list:
        """
        Determines priorities of fragments.

        Returns:
            list: Priorities of fragments.
        """

        # Get the sorted priorities of atoms in each fragment
        priorities_of_atoms_in_fragments = [
            list(sorted(self.priorities[atoms], reverse=True)) for atoms in self.fragment_indices]

        # Find the maximum number of atoms in any fragment
        max_number_of_atoms_in_fragment = 0

        for j in range(len(priorities_of_atoms_in_fragments)):
            max_number_of_atoms_in_fragment = max(max_number_of_atoms_in_fragment, len(priorities_of_atoms_in_fragments[j]))

        # Create a list of filler values to pad the fragment priorities to the same length
        filler = [0] * max_number_of_atoms_in_fragment

        # Pad the priorities of atoms in each fragment and calculate the fragment priorities
        equalized_priorities_of_atoms_in_fragments = [
            sublist[:max_number_of_atoms_in_fragment] + filler[len(sublist):] for sublist in priorities_of_atoms_in_fragments]
        
        self.fragment_priorities = Rank(equalized_priorities_of_atoms_in_fragments).priorities


    def get_adjacent_atoms(self):

        """
        Find adjacent atoms of each fragment in the molecule.

        The adjacent atoms are the atoms that are connected to a given
        fragment's core atoms, but do not belong to the fragment itself.

        Stores the adjacent atoms for each fragment in self.fragment_adjacent_atoms.
        """

        for fragment in self.fragment_indices:#

            # Find adjacent atoms for each core atom in the fragment

            fragment_adjacent_atom = list(set([adjacent_atom for core_atom in fragment for adjacent_atom in self.graph[core_atom] if adjacent_atom not in fragment]))

            # add it to the list of adjacent atoms

            self.fragment_adjacent_atoms.append(fragment_adjacent_atom)

    def get_fragment_cn_matrix(self):

        """
        Calculates the connectivity matrix between the fragments.

        Returns:
            None
        """
        # Loop over all pairs of fragments
        for i, ith_core_atoms in enumerate(self.fragment_indices):

            for j, jth_core_atoms in enumerate(self.fragment_adjacent_atoms):

                # Only consider upper triangular part of the matrix
                if j > i:
                    # Find the intersection of atoms between the two fragments

                    intersection = list(
                        set(ith_core_atoms).intersection(jth_core_atoms))

                    # If there is at least one intersection, update the connectivity matrix
                    
                    if intersection:

                        self.fragment_cn_matrix[i,j] += 1

                        self.fragment_cn_matrix[j,i] += 1




from collections import Counter
import numpy as np

class Repulsion:

    def __init__(self) -> None:
        """
        Initializes the repulsion constraints.
        """
        self.repulsion = []

        self.q2 = 2e3

    def add_repulsion_constraints(self):
        """
        Adds repulsion constraints for all atom-atom combinations.
        """
        #
        for i in range(self.n_atoms):

            for j in range(i+1, self.n_atoms):

                self.repulsion.append([i, j])

        # For each combination of atoms, add a charge.
        self.charges = [self.q2]*len(self.repulsion)

    def get_single_bond_repulsion(self):
        """
        Gets the repulsion constraints for single bonds. Used for only optimizing the whole molecule
        """
        # For each single bond, add a repulsion constraint.
        for single_bond in self.single_bonds:

            i = single_bond[0]

            j = single_bond[1]

            ith_adjacent_atoms = [atom for atom in self.graph[i] if atom != j]

            jth_adjacent_atoms = [atom for atom in self.graph[j] if atom != i]

            if (len(ith_adjacent_atoms) == 0) or (len(jth_adjacent_atoms) == 0):

                continue
            
            # Get the priorities of the adjacent atoms of the ith atom.
            ith_priorities = [self.priorities[atom] for atom in ith_adjacent_atoms]
            #  Get the priorities of the adjacent atoms of the jth atom.
            jth_priorities = [self.priorities[atom] for atom in jth_adjacent_atoms]

            # Get the highest unique priority of the adjacent atoms of the ith atom.
            ith_highest_priority = self.get_highest_unique_priority(ith_priorities)
            # Get the highest unique priority of the adjacent atoms of the jth atom.
            jth_highest_priority = self.get_highest_unique_priority(jth_priorities)

            # Get the atomic index with the highest priority of the ith atom.
            ith_chosen_atom = ith_adjacent_atoms[ith_priorities.index(ith_highest_priority)]
            # Get the atomic index with the highest priority of the jth atom.
            jth_chosen_atom = jth_adjacent_atoms[jth_priorities.index(jth_highest_priority)]
            # Add the repulsion constraint.
            self.repulsion.append([ith_chosen_atom, jth_chosen_atom])
            # Add the charge. Set to be larger than the normal charge to ensure that highest priority atoms are in anti positions.
            self.charges.append(5*self.q2)

    def get_highest_unique_priority(self, priorities):
        """
        Gets the highest unique priority from a list of priorities.

        Returns:
            int: highest unique priority
        """

        counter = dict(Counter(priorities))
        
        values = np.array([value for value in counter.values()])

        if all(values > 1):

            return max(priorities)

        highest_unique_value = max([priority for priority in priorities if counter[priority] == 1])

        if highest_unique_value is None:

            return max(priorities)

        return highest_unique_value
                

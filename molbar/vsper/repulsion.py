from collections import Counter
import numpy as np

class Repulsion:

    def __init__(self) -> None:

        self.repulsion = []

        self.q2 = 1e2

        self.add_repulsion_constraints()

    def add_repulsion_constraints(self):

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                if (j > i):

                    self.repulsion.append([i, j])

        self.charges = [self.q2]*len(self.repulsion)

    def get_single_bond_repulsion(self):
        
        for single_bond in self.single_bonds:

            i = single_bond[0]

            j = single_bond[1]

            ith_adjacent_atoms = [atom for atom in self.graph[i] if atom != j]

            jth_adjacent_atoms = [atom for atom in self.graph[j] if atom != i]

            if (len(ith_adjacent_atoms) == 0) or (len(jth_adjacent_atoms) == 0):

                continue

            ith_priorities = [self.priorities[atom] for atom in ith_adjacent_atoms]

            jth_priorities = [self.priorities[atom] for atom in jth_adjacent_atoms]

            ith_highest_priority = self.get_highest_unique_priority(ith_priorities)

            jth_highest_priority = self.get_highest_unique_priority(jth_priorities)

            ith_chosen_atom = ith_adjacent_atoms[ith_priorities.index(ith_highest_priority)]

            jth_chosen_atom = jth_adjacent_atoms[jth_priorities.index(jth_highest_priority)]

            self.repulsion.append([ith_chosen_atom, jth_chosen_atom])

            self.charges.append(5*self.q2)

    def get_highest_unique_priority(self, priorities):

        counter = dict(Counter(priorities))
        
        values = np.array([value for value in counter.values()])

        if all(values > 1):

            return max(priorities)

        highest_unique_value = max([priority for priority in priorities if counter[priority] == 1])

        if highest_unique_value is None:

            return max(priorities)

        return highest_unique_value
                
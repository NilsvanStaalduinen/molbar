import numpy as np

class FragProperties:

    def __init__(self) -> None:

        self.n_fragments = len(self.fragment_indices)

        self.fragment_cn_matrix = np.zeros((self.n_fragments,self.n_fragments))

        self.fragment_adjacent_atoms = []

        self.get_adjacent_atoms()

        self.get_fragment_cn_matrix()

        self.fragment_priorities = np.random.randint(1, self.n_fragments+1, self.n_fragments)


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




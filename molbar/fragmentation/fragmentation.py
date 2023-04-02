from molbar.fragmentation.types.allene import AlleneFragment
from molbar.fragmentation.types.rings import RingFragment
from molbar.fragmentation.types.double_bonds import DoubleBondFragment
from molbar.fragmentation.fragment_graph import FragmentGraph 

class Fragmentation(FragmentGraph, DoubleBondFragment, RingFragment, AlleneFragment):

    def __init__(self) -> None:
        """
        Initialize the fragmentation object and its attributes.
        """

        FragmentGraph.__init__(self)

        DoubleBondFragment.__init__(self)

        AlleneFragment.__init__(self)

        self.fragment_indices = []

    def cut_molecule(self):

        """
        Method to cut the molecule into fragments and generate constraints for it.
        """

        self.add_double_bond_constraints()

        self.add_all_ring_constraints()

        self.add_allene_constraints()

        self.add_triple_bonds()

        self.add_single_atoms()

        self.merge_fragments()

        del self.accepted_double_bonds

    def add_triple_bonds(self):
        """
        Add triple bonds to the fragment indices.
        """

        for triple_bond in self.triple_bonds:

            self.fragment_indices.append(triple_bond)

    def add_single_atoms(self):
        """
        Add single atoms to the fragment indices.
        """

        # Get the indices of all atoms that are not part of any fragment
        single_fragment_atoms = list(
            set(range(self.n_atoms)) - set([j for fragment in self.fragment_indices for j in fragment]))

        # Get the number of adjacent atoms for each single atom in the molecule
        n_adjacent_atoms = {atom: len(self.graph[atom]) for atom in single_fragment_atoms}

        # Sort the single atoms by the number of adjacent atoms in decreasing order
        sorted_n_adjacent_atoms = sorted(n_adjacent_atoms.items(), key=lambda x:x[1], reverse=True)

        # Get the sorted single atoms
        sorted_single_atoms = [pair[0] for pair in sorted_n_adjacent_atoms]

        # Add single atoms to the fragment indices
        for atom in sorted_single_atoms:

            # Add single atoms that have at least one adjacent atom
            if len(self.graph[atom]) > 1:

                self.fragment_indices.append([atom])

    







                            



                        


            

    
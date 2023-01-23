import numpy as np
import networkx as nx
from molbar.helper.vector import Vector
from molbar.fragmentation.types.allene import AlleneFragment
from molbar.fragmentation.types.rings import RingFragment
from molbar.fragmentation.types.double_bonds import DoubleBondFragment
from molbar.fragmentation.fragment_graph import FragmentGraph 

class Fragmentation(FragmentGraph, DoubleBondFragment, RingFragment, AlleneFragment):

    def __init__(self) -> None:

        self.fragment_indices = []

        self.fragmentate()

        FragmentGraph.__init__(self)

        self.add_special_cases_constraints()

    
    def add_special_cases_constraints(self):

        AlleneFragment.__init__(self)

    
    def fragmentate(self) -> tuple:

        self.add_double_bonds()

        self.add_triple_bonds()

        self.add_rings()

        self.add_single_atoms()


    def add_rings(self):

        for ring in self.rings:

            RingFragment.__init__(self, ring)
    

    def add_double_bonds(self):

        self.accepted_double_bonds = []

        for double_bond in self.double_bonds:

            DoubleBondFragment.__init__(self, double_bond)

        self.accepted_double_bond_atoms = set([atom for double_bond in self.accepted_double_bonds for atom in double_bond])

    def add_triple_bonds(self):

        for triple_bond in self.triple_bonds:

            self.fragment_indices.append(triple_bond)

    def add_single_atoms(self):

        single_fragment_atoms = list(
            set(range(self.n_atoms)) - set([j for fragment in self.fragment_indices for j in fragment]))

        n_adjacent_atoms = {atom: len(self.graph[atom]) for atom in single_fragment_atoms}

        sorted_n_adjacent_atoms = sorted(n_adjacent_atoms.items(), key=lambda x:x[1], reverse=True)

        sorted_single_atoms = [pair[0] for pair in sorted_n_adjacent_atoms]
        
        for atom in sorted_single_atoms:

            if len(self.graph[atom]) >= 2:

                self.fragment_indices.append([atom])

    







                            



                        


            

    
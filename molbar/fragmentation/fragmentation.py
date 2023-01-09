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

        self.add_rings()

        self.add_double_bonds()

        self.add_triple_bonds()

        self.add_single_atoms()


    def add_rings(self):

        for ring in self.rings:

            RingFragment.__init__(self, ring)
    

    def add_double_bonds(self):

        for double_bond in self.double_bonds:

            DoubleBondFragment.__init__(self, double_bond)

            
    def add_triple_bonds(self):

        for triple_bond in self.triple_bonds:

            self.fragment_indices.append(triple_bond)

    def add_single_atoms(self):

        single_fragment_atoms = list(
            set(range(self.n_atoms)) - set([j for fragment in self.fragment_indices for j in fragment]))

        for atom in single_fragment_atoms:

            if len(self.graph[atom]) >= 2 | ((self.nuclei_charges[atom] >= 14) & (self.geometry_classes[atom] == "trigonal_pyramidal")):

                self.fragment_indices.append([atom])

    







                            



                        


            

    
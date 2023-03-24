from molbar.graph.tdgraph import TDGraph
from molbar.idealization.idealization import Idealization
from molbar.fragmentation.types.allene import AlleneFragment
from molbar.fragmentation.types.rings import RingFragment
from molbar.fragmentation.types.double_bonds import DoubleBondFragment
from molbar.properties.priorities import Priorities
import numpy as np
import os 
import json
import shutil

class FullOpt(TDGraph, Priorities, RingFragment,DoubleBondFragment,AlleneFragment):

    def __init__(self, file="coord.xyz", constraints = []) -> None:

        self.file = file

        self.prepare_debug()

        self.pre_constraints = constraints

        TDGraph.__init__(self)

        Priorities.__init__(self)

        self.fragment_indices = []

        DoubleBondFragment.__init__(self)

        AlleneFragment.__init__(self)

        RingFragment.__init__(self)

        self.prepare_constraints()

        Indexing(self.n_atoms, self.geometry, self.atoms, 0, self.masses, self.bonds, self.angles, self.dihedrals, self.repulsion, file, fragment_id=0, debug=True)

    def prepare_debug(self):

        self.debug_path = self.file.replace(".xyz", "")
  
        if os.path.isdir(self.debug_path):

            shutil.rmtree(self.debug_path, ignore_errors=True)

        os.mkdir(self.debug_path)


    def prepare_constraints(self):

        pathfile = os.path.dirname(os.path.realpath(__file__))

        with open(os.path.join(pathfile, "..", "data", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        bonds = [[bond[0], bond[1]] for bond in np.argwhere(self.cn_matrix == 1) if bond[1] > bond[0]]

        self.bonds = [[bond[0], bond[1], self.get_bond_length(bond)] for bond in bonds]

        self.get_charges()

        self.angles = [[angle[0], angle[1], angle[2], angle[3]*np.pi/180.0] for angles in self.constrained_angles.values() for angle in angles]

        self.dihedrals = [[dihedral[0], dihedral[1], dihedral[2], dihedral[3], dihedral[4]*np.pi/180.0] for dihedrals in self.constrained_dihedrals.values() for dihedral in dihedrals]

    def get_bond_length(self, bond):

        ith_atom = bond[0]

        jth_atom = bond[1]

        d0 = self.covalent_radii[self.atoms[ith_atom]] + self.covalent_radii[self.atoms[jth_atom]]

        return d0
    

    def get_charges(self):

        self.repulsion = []
        
        for bond in self.bonds:

            if (bond[:2] not in self.double_bonds) | (bond[:2] not in self.triple_bonds):

                ith_adjacent_atoms = [atom for atom in self.graph[bond[0]] if atom != bond[1]]

                ith_adjacent_priorities = [self.priorities[atom] for atom in ith_adjacent_atoms]

                jth_adjacent_atoms = [atom for atom in self.graph[bond[1]] if atom != bond[0]]

                jth_adjacent_priorities = [self.priorities[atom] for atom in jth_adjacent_atoms]

                if (len(ith_adjacent_atoms) == 0) | (len(jth_adjacent_atoms) == 0):

                    continue

                ith_chosen_atom = self.get_highest_prio_atom(ith_adjacent_atoms, ith_adjacent_priorities)

                jth_chosen_atom = self.get_highest_prio_atom(jth_adjacent_atoms, jth_adjacent_priorities)

                if jth_chosen_atom > ith_chosen_atom:

                    self.repulsion.append([ith_chosen_atom, jth_chosen_atom, 1e3])

                elif jth_chosen_atom < ith_chosen_atom:

                    self.repulsion.append([jth_chosen_atom, ith_chosen_atom, 1e3])

                else:

                    continue


        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                if j > i:

                    if [i, j, 1e3] not in self.repulsion:

                        self.repulsion.append([i, j, 1e2])

            
    def get_highest_prio_atom(self, group, prios):

        for prio in sorted(prios, reverse=True):

            if prios.count(prio) == 1:

                return group[prios.index(prio)]

        return group[0]


        


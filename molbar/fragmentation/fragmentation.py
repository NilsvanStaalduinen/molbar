import numpy as np
import networkx as nx
from molbar.helper.vector import Vector
from molbar.fragmentation.special_cases.allene import AlleneFragment

class Fragmentation(AlleneFragment):

    def __init__(self) -> None:

        self.fragment_indices = []

        self.fragmentate()

        self.merge_fragments()

        self.add_special_cases_constraints()

    def merge_fragments(self):

        fragment_graph = self.prepare_fragment_graph()

        connected_components = nx.connected_components(fragment_graph)

        merged_fragment_indices = []

        for connected_fragments in connected_components:

            merged_core_atoms = list(set([atomic_id for id in connected_fragments for atomic_id in self.fragment_indices[id]]))

            merged_fragment_indices.append(merged_core_atoms)

        self.fragment_indices = merged_fragment_indices

    def add_special_cases_constraints(self):

        AlleneFragment.__init__(self)


    def prepare_fragment_graph(self) -> nx.Graph:

        graph = nx.Graph()

        fragments = list(range(len(self.fragment_indices)))

        graph.add_nodes_from(fragments)

        edges = []

        for i in fragments:

            for j in fragments:

                if j > i:

                    ith_fragment = self.fragment_indices[i]

                    jth_fragment = self.fragment_indices[j]

                    intersection = list(
                        set(ith_fragment).intersection(jth_fragment))

                    if len(intersection) >= 1:

                        edges.append([i, j])

        graph.add_edges_from(edges)

        return graph


    def add_rings(self):

        for ring in self.rings:

            self.fragment_indices.append(ring)

            self.add_ring_constraint(ring)

    def add_double_bonds(self):

        for double_bond in self.double_bonds:

            condition = self.check_double_bond(double_bond)

            if condition:

                self.fragment_indices.append(double_bond)


    def add_triple_bonds(self):

        for triple_bond in self.triple_bonds:

            self.fragment_indices.append(triple_bond)

    def add_single_atoms(self):

        single_fragment_atoms = list(
            set(range(self.n_atoms)) - set([j for fragment in self.fragment_indices for j in fragment]))

        for atom in single_fragment_atoms:

            if len(self.graph[atom]) > 2:

                self.fragment_indices.append([atom])


    def fragmentate(self) -> tuple:
        """
        Fragmentates a molecule into fragments of type "double bond", "triple bond", "ring", "atom".

        Returns:
            tuple of fragments (list), fragment_adjacent_atoms (list), fragment_center_atoms (list), fragment_type (list) 
        """

        self.add_rings()

        self.add_double_bonds()

        self.add_triple_bonds()

        self.add_single_atoms()

    def add_ring_constraint(self, ring):

        for i in range(len(ring)):

            ring_atom = ring[i]

            constrained_dihedral = [ring[i-3],ring[i-2],ring[i-1],ring_atom, 0.0]

            if ring_atom in self.constrained_dihedrals.keys():

                existing_dihedrals = self.constrained_dihedrals[ring_atom]

                existing_dihedrals.append(constrained_dihedral)

                self.constrained_dihedrals[ring_atom] = existing_dihedrals

            else:

                self.constrained_dihedrals[ring_atom] = [constrained_dihedral]


    def check_double_bond(self, bond):

        i = bond[0]

        j = bond[1]

        vsepr_condition = self.check_double_bond_geometry(i, j)

        if vsepr_condition == 0:

            return False

        elif vsepr_condition == 2:

            return True

        else:

            dihedral_constraints = self.get_double_bond_dihedral_constraints(i,j)

            if len(dihedral_constraints) > 0:

                if i in self.constrained_dihedrals.keys():

                    self.constrained_dihedrals[i] += dihedral_constraints

                else:

                    self.constrained_dihedrals[i] = dihedral_constraints

                return True

            else:

                return False 


    def check_double_bond_geometry(self, i, j):

        ith_geometry_class = self.geometry_classes[i] in [
                "bent", "trigonal_planar", "linear_cn2"]

        jth_geometry_class = self.geometry_classes[j] in [
                "bent", "trigonal_planar", "linear_cn2"]

        if (ith_geometry_class == False) | (jth_geometry_class == False):

            return 0

        elif (self.geometry_classes[i] == "linear_cn2") | (self.geometry_classes[j] == "linear_cn2"):

            return 2

        else:

            return 1

    def get_double_bond_dihedral_constraints(self, i, j):

        ith_adjacent_atoms = [
            adjacent_atom for adjacent_atom in self.graph[i] if adjacent_atom != j]

        jth_adjacent_atoms = [
            adjacent_atom for adjacent_atom in self.graph[j] if adjacent_atom != i]

        dihedrals = []

        for ith_adjacent_atom in ith_adjacent_atoms:

            for jth_adjacent_atom in jth_adjacent_atoms:

                real_dihedral = Vector(self.geometry[[ith_adjacent_atom, i, j, jth_adjacent_atom]]).calculate_dihedral()

                deviations = {-180.0: np.abs(-180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral)}

                ideal_dihedral = min(deviations, key=deviations.get)

                abs_deviation = np.abs(ideal_dihedral-real_dihedral)

                if abs_deviation > 45.0:

                        return []

                dihedrals.append([ith_adjacent_atom, i, j, jth_adjacent_atom, ideal_dihedral])

        return dihedrals


    







                            



                        


            

    
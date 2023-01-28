import networkx as nx
import numpy as np
from molbar.idealization.indexing import Indexing
from molbar.graph.distances import Distances
import sys
class FragmentCat:

    def __init__(self, ith_fragment, core_atoms) -> None:

        self.ith_fragment = ith_fragment

        self.core_atoms = core_atoms

        self.categorize_fragment()
    

    def categorize_fragment(self):

        n_core_atoms = len(self.core_atoms)

        adjacent_atoms = self.fragment_adjacent_atoms[self.ith_fragment]

        all_atom_indices = self.core_atoms + adjacent_atoms

        fragment_priorities = self.priorities_of_atoms_in_fragment[self.ith_fragment]

        conversion = {atom: j for j, atom in enumerate(all_atom_indices)}

        fragment_geometry = self.geometry[all_atom_indices]

        fragment_atoms = self.atoms[all_atom_indices]

        n_atoms_fragment = len(all_atom_indices)

        constrained_bonds, constrained_angles, constrained_dihedrals = self.index_constraints(fragment_atoms, all_atom_indices, self.core_atoms, fragment_priorities, conversion)

        fragment_graph = self.get_fragment_graph(constrained_bonds)

        inner_fragment_distance_matrix = Distances(n_atoms_fragment, fragment_graph).distance_matrix

        Indexed_Fragment = Indexing(n_atoms_fragment, fragment_geometry, fragment_atoms, n_core_atoms, fragment_priorities, inner_fragment_distance_matrix,  constrained_bonds, constrained_angles, constrained_dihedrals, self.file, self.ith_fragment, self.debug)

        self.diastereomeric_indices.append(Indexed_Fragment.diastereomeric_index)

        self.enantiomeric_indices.append(Indexed_Fragment.enantiomeric_index)

        self.convergence_types.append(Indexed_Fragment.convergence_type)

        self.final_energies.append(Indexed_Fragment.energy)

    def index_constraints(self, atoms, all_atoms_indices, core_atoms, fragment_priorities, conversion):

        constrained_angles = [constrained_angle for core_atom in core_atoms for constrained_angle in self.index_angles(core_atom, conversion) if constrained_angle != []]

        constrained_dihedrals = [constrained_dihedral for core_atom in core_atoms for constrained_dihedral in self.index_dihedrals(core_atom, conversion) if constrained_dihedral != []]

        constrained_bonds = self.define_bonds(all_atoms_indices, atoms, fragment_priorities)

        self.fragment_bonds.append(constrained_bonds)

        self.fragment_angles.append(constrained_angles)

        self.fragment_dihedrals.append(constrained_dihedrals)

        return constrained_bonds, constrained_angles, constrained_dihedrals

    def define_bonds(self, all_atoms_indices, atoms, fragment_priorities):

        filtered_cn_matrix = self.cn_matrix[np.ix_(all_atoms_indices, all_atoms_indices)]

        bonds = [[bond[0], bond[1]] for bond in np.argwhere(filtered_cn_matrix == 1) if bond[1] > bond[0]]

        bonds_with_constrain = [[bond[0], bond[1], self.get_bond_length(atoms, bond)] for n, bond in enumerate(bonds)]

        return bonds_with_constrain

    def get_bond_length(self, atoms, bond):

        ith_atom = bond[0]

        jth_atom = bond[1]

        d0 = self.covalent_radii[atoms[ith_atom]] + self.covalent_radii[atoms[jth_atom]]

        return d0

    def index_dihedrals(self, atom, conversion):

        try:

            dihedrals = self.constrained_dihedrals[atom] 

        except KeyError:

            return []

        indexed_dihedrals = []

        for dihedral in dihedrals:

            try:

                indexed_dihedral = [conversion[dihedral[0]],conversion[dihedral[1]], conversion[dihedral[2]],conversion[dihedral[3]], dihedral[4]*np.pi/180.0]

                indexed_dihedrals.append(indexed_dihedral)
                
            except KeyError:

                continue

        return indexed_dihedrals

    def index_angles(self, atom, conversion):

        try:

            angles = self.constrained_angles[atom] 

            angles = [[conversion[angle[0]],conversion[angle[1]], conversion[angle[2]], angle[3]*np.pi/180.0] for angle in angles]

            return angles

        except KeyError:

            return []

    def get_fragment_graph(self, bonds):

        nx_graph = nx.Graph()

        nx_graph.add_edges_from([bond[:2] for bond in bonds])

        return nx_graph



import numpy as np
from molbar.idealization.indexing import Indexing

class Categorization:

    def __init__(self) -> None:

        self.enantiomeric_indices = []

        self.diastereomeric_indices = []

        self.categorize_fragments()


    def categorize_fragments(self):

        for i, core_atoms in enumerate(self.fragment_indices):

            self.categorize_fragment(i, core_atoms)

            
    def categorize_fragment(self, i, core_atoms):

        adjacent_atoms = self.fragment_adjacent_atoms[i]

        all_atoms = core_atoms + adjacent_atoms

        fragment_priorities = [self.priorities[atom] for atom in all_atoms]

        conversion = {atom: j for j, atom in enumerate(all_atoms)}

        constrained_bonds, constrained_angles, constrained_dihedrals = self.index_constraints(all_atoms, core_atoms, conversion)

        fragment_geometry = self.geometry[all_atoms]

        n_atoms_fragment = len(all_atoms)

        Indexed_Fragment = Indexing(n_atoms_fragment, fragment_geometry, fragment_priorities, constrained_bonds, constrained_angles, constrained_dihedrals)

        self.diastereomeric_indices.append(Indexed_Fragment.diastereomeric_index)

        self.enantiomeric_indices.append(Indexed_Fragment.enantiomeric_index)


    
    def index_constraints(self, all_atoms, core_atoms, conversion):

        constrained_angles = [constrained_angle for core_atom in core_atoms for constrained_angle in self.index_angles(core_atom, conversion) if constrained_angle != []]

        constrained_dihedrals = [constrained_dihedral for core_atom in core_atoms for constrained_dihedral in self.index_dihedrals(core_atom, conversion) if constrained_dihedral != []]

        constrained_bonds = self.define_bonds(all_atoms)

        return constrained_bonds, constrained_angles, constrained_dihedrals

    def define_bonds(self, all_atoms):

        filtered_cn_matrix = self.cn_matrix[np.ix_(all_atoms, all_atoms)]

        bonds = [[bond[0], bond[1]] for bond in np.argwhere(filtered_cn_matrix == 1) if bond[1] > bond[0]]

        return bonds
       
    def index_dihedrals(self, atom, conversion):

        try:

            dihedrals = self.constrained_dihedrals[atom] 

            dihedrals = [[conversion[dihedral[0]],conversion[dihedral[1]], conversion[dihedral[2]],conversion[dihedral[3]], dihedral[4]] for dihedral in dihedrals]

            return dihedrals

        except KeyError:

            return []

    def index_angles(self, atom, conversion):

        try:

            angles = self.constrained_angles[atom] 

            angles = [[conversion[angle[0]],conversion[angle[1]], conversion[angle[2]], angle[3]] for angle in angles]

            return angles

        except KeyError:

            return []







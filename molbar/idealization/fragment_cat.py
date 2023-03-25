import networkx as nx
import numpy as np
from molbar.idealization.idealization import Idealization

class FragmentCat:

    def __init__(self) -> None:

        pass
    
    def categorize_fragment(self, ith_fragment, core_atoms):

        self.IdealizationObject = Idealization(self.debug, get_index = True)

        self.IdealizationObject.optfilename = str(ith_fragment + 1)

        self.IdealizationObject.n_core_atoms = len(core_atoms)

        adjacent_atoms = self.fragment_adjacent_atoms[ith_fragment]

        self.all_atom_indices = core_atoms + adjacent_atoms

        self.IdealizationObject.atoms = self.atoms[self.all_atom_indices]

        self.IdealizationObject.geometry = self.geometry[self.all_atom_indices]

        self.IdealizationObject.priorities = self.priorities_of_atoms_in_fragment[ith_fragment]

        self.IdealizationObject.n_atoms = len(self.all_atom_indices)

        self.IdealizationObject.fragment_id = ith_fragment

        self.IdealizationObject.debug_path = self.debug_path
  
        self.conversion = {atom: j+1 for j, atom in enumerate(self.all_atom_indices)}

        self.get_frag_constraints()

        self.IdealizationObject.start()

        self.diastereomeric_indices.append(self.IdealizationObject.diastereomeric_index)

        self.enantiomeric_indices.append(self.IdealizationObject.enantiomeric_index)

        self.convergence_types.append(self.IdealizationObject.convergence_type)

        self.final_energies.append(self.IdealizationObject.energy)

    def get_frag_constraints(self):

        self.get_frag_bond_constraints()

        self.get_frag_angle_constraints()

        self.get_frag_dihedral_constraints()

        self.get_frag_charges()

    def get_frag_bond_constraints(self):
         
        constrained_bonds = []

        constraints = []

        for i, bond in enumerate(self.bonds):

            if (bond[0] in self.all_atom_indices) & (bond[1] in self.all_atom_indices):

                constrained_bonds.append([self.conversion[bond[0]], self.conversion[bond[1]]])

                constraints.append(self.ideal_bonds[i])

        self.IdealizationObject.bonds = np.asfortranarray(constrained_bonds).transpose()

        self.IdealizationObject.ideal_bonds = np.asfortranarray(constraints)

        self.fragment_bonds.append([bond + [constraints[i]] for i, bond in enumerate(constrained_bonds)])

    def get_frag_angle_constraints(self):
             
            constrained_angles = []

            constraints = []
    
            for i, angle in enumerate(self.angles):
                    
                    if angle == [14,13,19]:
                         pass
                    
                    if (angle[0] in self.all_atom_indices) & (angle[1] in self.all_atom_indices) & (angle[2] in self.all_atom_indices):
        
                        constrained_angles.append([self.conversion[angle[0]], self.conversion[angle[1]], self.conversion[angle[2]]])
    
                        constraints.append(self.ideal_angles[i]*np.pi/180.0)

            self.IdealizationObject.angles = np.asfortranarray(constrained_angles).transpose()

            self.IdealizationObject.ideal_angles = constraints

            self.fragment_angles.append([angle + [constraints[i]] for i, angle in enumerate(constrained_angles)])

    def get_frag_dihedral_constraints(self):
         
        constrained_dihedrals = []

        constraints = []

        for i, dihedral in enumerate(self.dihedrals):
                
                if (dihedral[0] in self.all_atom_indices) & (dihedral[1] in self.all_atom_indices) & (dihedral[2] in self.all_atom_indices) & (dihedral[3] in self.all_atom_indices):
    
                    constrained_dihedrals.append([self.conversion[dihedral[0]], self.conversion[dihedral[1]], self.conversion[dihedral[2]], self.conversion[dihedral[3]]])

                    constraints.append(self.ideal_dihedrals[i]*np.pi/180.0)

        self.IdealizationObject.dihedrals =  np.asfortranarray(constrained_dihedrals).transpose()

        self.IdealizationObject.ideal_dihedrals =  np.asfortranarray(constraints)

        self.fragment_dihedrals.append([dihedral + [constraints[i]] for i, dihedral in enumerate(constrained_dihedrals)])


    def get_frag_charges(self):

        constrained_repulsion = []

        constrained_charges = []

        for i, repulsive in enumerate(self.repulsion):
                
                if (repulsive[0] in self.all_atom_indices) & (repulsive[1] in self.all_atom_indices):
                     
                    constrained_repulsion.append([self.conversion[repulsive[0]], self.conversion[repulsive[1]]])

                    constrained_charges.append(self.charges[i])
                     
        self.IdealizationObject.repulsion = np.asfortranarray(constrained_repulsion).transpose()

        self.IdealizationObject.charges = np.asfortranarray(constrained_charges)
         

    def get_fragment_graph(self, bonds):

        nx_graph = nx.Graph()

        nx_graph.add_edges_from([bond[:2] for bond in bonds])

        return nx_graph



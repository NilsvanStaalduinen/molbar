
import json
import os

class Debug:

    def __init__(self):

        self.debug_file_path = os.path.join(self.debug_path, "debug.json")
    
        self.debug_data = {}

        self.write()

    
    def write(self):

        if self.mode == "confacc":

            self.write_file_confacc()

        elif self.mode == "topo":

            self.write_file_topo()

        else:

            self.write_file_mb()

        with open(self.debug_file_path, 'w') as debug_file:

            json.dump(self.debug_data, debug_file, indent = 5)


    def write_file_mb(self):

        self.write_barcode()

        self.write_timing()

        self.write_graph_properties()

        self.write_priorites()

        self.write_bond_properties()

        self.write_fragment_properties()

    def write_file_confacc(self):

        self.write_graph_properties()

        self.write_priorites()

        self.write_bond_properties()

    def write_file_topo(self):

        self.debug_data["MolBar"] = self.identifier

    def write_barcode(self):

        self.debug_data["MolBar"] = self.identifier

        self.debug_data["diastereomeric_indices"] = {str(i+1): str(self.diastereomeric_indices[i]) for i in range(self.n_fragments)}

        self.debug_data["enantiomeric_indices"] = {str(i+1): str(self.enantiomeric_indices[i]) for i in range(self.n_fragments)}

    
    def write_timing(self):

        self.debug_data["Timing"] = str(self.duration)

        
    def write_graph_properties(self):

        debug_graph = {str(key+1): [str(adjacent_atom+1) for adjacent_atom in adjacent_atoms] for key, adjacent_atoms in self.graph.items()}

        debug_rings = [[str(atom+1) for atom in ring] for ring in self.rings]

        self.debug_data["graph"] = debug_graph

        self.debug_data["rings"] = debug_rings

    def write_priorites(self):

        debug_priorities = {str(atom+1): str(prio) for atom, prio in enumerate(self.priorities)}

        self.debug_data["priorities"] = debug_priorities


    def write_bond_properties(self):

        debug_db = [[str(bond[0]+1), str(bond[1]+1)] for bond in self.double_bonds]

        debug_tb = [[str(bond[0]+1), str(bond[1]+1)] for bond in self.triple_bonds]

        self.debug_data["double_bond"] = debug_db

        self.debug_data["triple_bond"] = debug_tb


    def write_fragment_properties(self):

        debug_fragments = {}

        if self.n_fragments > 0:

            debug_fragments["fragment_priorities"] = [str(priority) for priority in self.fragment_priorities]

            debug_fragments["adjacent_fragments"] = {str(i): [str(j) for j, cn in enumerate(row) if cn == 1] for i, row in enumerate(self.fragment_cn_matrix)}
            
            for i in range(self.n_fragments):

                fragment_properties = {}

                all_atom_indices = self.fragment_indices[i] + self.fragment_adjacent_atoms[i]

                conversion = {atom: j for j, atom in enumerate(all_atom_indices)}

                fragment_properties["convergence"] = self.convergence_types[i]

                fragment_properties["final_energy"] = self.final_energies[i]

                fragment_properties["core_atoms"] = [str(atom+1) for atom in self.fragment_indices[i]]

                fragment_properties["adjacent_atoms"] = [str(atom+1) for atom in self.fragment_adjacent_atoms[i]]

                fragment_properties["priorities_of_atoms"] = {str(j+1): str(prio) for j, prio in enumerate(self.priorities_of_atoms_in_fragment[i])}

                fragment_properties["VSEPR"] = {str(conversion[atom]+1): self.geometry_classes[atom] for atom in all_atom_indices}

                fragment_properties["bond_constraints"] = [[str(bond[0]+1), str(bond[1]+1), str(bond[2])] for bond in self.fragment_bonds[i]]

                fragment_properties["angle_constraints"] = [[str(angle[0]+1), str(angle[1]+1),str(angle[2]+1), str(angle[3])] for angle in self.fragment_angles[i]]

                fragment_properties["dihedral_constraints"] = [[str(angle[0]+1), str(angle[1]+1),str(angle[2]+1), str(angle[3]+1), str(angle[4]) ]for angle in self.fragment_dihedrals[i]]

                debug_fragments[str(i+1)] = fragment_properties

            self.debug_data["fragments"] = debug_fragments

        else:

            self.debug_data["fragments"] = "no fragments"

























import json
import os

class Debug:

    def __init__(self):

        self.debug_file_path = os.path.join(self.debug_path, "debug.json")
    
        self.debug_data = {}
    
    def write_debug_file(self):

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

        self.debug_data["relative_configuration_indices"] = {int(i+1): self.relconf_indices[i] for i in range(self.n_fragments)}

        self.debug_data["absolute_configuration_indices"] = {int(i+1): self.absconf_indices[i] for i in range(self.n_fragments)}

    
    def write_timing(self):

        self.debug_data["Timing"] = float(self.duration)

        
    def write_graph_properties(self):

        debug_graph = {int(key+1): [int(adjacent_atom+1) for adjacent_atom in adjacent_atoms] for key, adjacent_atoms in self.graph.items()}

        debug_rings = [[int(atom+1) for atom in ring] for ring in self.rings]

        self.debug_data["elements"] = [atom for atom in self.atoms]

        self.debug_data["graph"] = debug_graph

        self.debug_data["rings"] = debug_rings

    def write_priorites(self):

        debug_priorities = {int(atom+1): int(prio) for atom, prio in enumerate(self.priorities)}

        self.debug_data["priorities"] = debug_priorities


    def write_bond_properties(self):

        debug_sb = [[int(bond[0]+1), int(bond[1]+1)] for bond in self.single_bonds]

        debug_db = [[int(bond[0]+1), int(bond[1]+1)] for bond in self.double_bonds]

        debug_tb = [[int(bond[0]+1), int(bond[1]+1)] for bond in self.triple_bonds]

        self.debug_data["single_bonds"] = debug_sb

        self.debug_data["double_bonds"] = debug_db

        self.debug_data["triple_bonds"] = debug_tb


    def write_fragment_properties(self):

        debug_fragments = {}

        if self.n_fragments > 0:

            debug_fragments["fragment_priorities"] = [int(priority) for priority in self.fragment_priorities]

            debug_fragments["adjacent_fragments"] = {int(i): [int(j) for j, cn in enumerate(row) if cn == 1] for i, row in enumerate(self.fragment_cn_matrix)}
            
            for i in range(self.n_fragments):

                fragment_properties = {}

                all_atom_indices = self.fragment_indices[i] + self.fragment_adjacent_atoms[i]

                conversion = {atom: j for j, atom in enumerate(all_atom_indices)}

                fragment_properties["convergence"] = self.convergence_types[i]

                fragment_properties["final_energy"] = self.final_energies[i]

                fragment_properties["core_atoms"] = [int(atom+1) for atom in self.fragment_indices[i]]

                fragment_properties["adjacent_atoms"] = [int(atom+1) for atom in self.fragment_adjacent_atoms[i]]

                fragment_properties["priorities_of_atoms"] = {int(j+1): int(prio) for j, prio in enumerate(self.priorities_of_atoms_in_fragment[i])}

                fragment_properties["VSEPR"] = {int(conversion[atom]+1): self.geometry_classes[atom] for atom in all_atom_indices}

                fragment_properties["bond_constraints"] = [[int(bond[0]), int(bond[1]), float(bond[2])] for bond in self.fragment_bonds[i]]

                fragment_properties["angle_constraints"] = [[int(angle[0]), int(angle[1]),int(angle[2]), float(angle[3])] for angle in self.fragment_angles[i]]

                fragment_properties["dihedral_constraints"] = [[int(angle[0]), int(angle[1]),int(angle[2]), int(angle[3]), float(angle[4]) ]for angle in self.fragment_dihedrals[i]]

                debug_fragments[int(i+1)] = fragment_properties

            self.debug_data["fragments"] = debug_fragments

        else:

            self.debug_data["fragments"] = "no fragments"
























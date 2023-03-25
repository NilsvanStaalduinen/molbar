import numpy as np
from molbar.helper.vector import Vector


class AlleneFragment:

    def __init__(self) -> None:

        self.current_fragment = []

        self.current_geometry_classes = []

        self.first_adjacent_atoms = []

        self.second_adjacent_atoms = []

        self.trigonal_atoms = []

        self.first_trigonal_atom = np.nan

        self.second_trigonal_atom = np.nan

        self.linear_atom = np.nan

        self.current_fragment = []

        self.current_geometry_classes = []

        self.add_allene_constraints()

        self.del_allene_variables()

    def del_allene_variables(self):

        del self.first_adjacent_atoms

        del self.second_adjacent_atoms

        del self.trigonal_atoms

        del self.first_trigonal_atom

        del self.second_trigonal_atom

        del self.linear_atom

        del self.current_fragment
        
        del self.current_geometry_classes

    def check_conditions(self, fragment):

        self.check_n_atoms(fragment)

    def check_n_atoms(self):

        if (len(self.current_fragment) == 3):

            return True

        else:

            return False

    def check_elements(self):

        elements = [self.atoms[core_atom]
                    for core_atom in self.current_fragment]

        condition = all([element == "C" for element in elements])

        if condition:

            return True

        else:

            return False

    def check_geometry(self):

        self.current_geometry_classes = [
            self.geometry_classes[core_atom] for core_atom in self.current_fragment]

        condition2 = self.current_geometry_classes.count("linear_cn2") == 1

        condition3 = self.current_geometry_classes.count(
            "trigonal_planar") == 2

        if condition2 & condition3:

            return True

        else:

            return False

    def check_connectivity(self):

        self.linear_atom = self.current_fragment[self.current_geometry_classes.index(
            "linear_cn2")]

        self.trigonal_atoms = [
            core_atom for core_atom in self.current_fragment if core_atom != self.linear_atom]

        condition4 = sorted(self.graph[self.linear_atom]) == sorted(
            self.trigonal_atoms)

        condition5 = self.trigonal_atoms[0] not in self.graph[self.trigonal_atoms[1]]

        if condition4 & condition5:

            return True

        else:

            return False

    def get_adjacent_atoms_to_allene_core(self):

        self.first_trigonal_atom = self.trigonal_atoms[0]

        self.second_trigonal_atom = self.trigonal_atoms[1]

        self.first_adjacent_atoms = [
            atom for atom in self.graph[self.first_trigonal_atom] if atom != self.linear_atom]

        self.second_adjacent_atoms = [
            atom for atom in self.graph[self.second_trigonal_atom] if atom != self.linear_atom]

    def get_ideal_allene_dihedral(self,dihedral):

        real_dihedral = Vector(
            self.geometry[dihedral]).calculate_dihedral()

        deviations = {90.0: np.abs(
            90.0-real_dihedral), -90.0: np.abs(-90.0-real_dihedral)}

        ideal_dihedral = min(deviations, key=deviations.get)

        abs_deviation = np.abs(ideal_dihedral-real_dihedral)

        if abs_deviation > 30.0:

            return None

        return ideal_dihedral

    def find_dihedral_constraints(self):

        dihedrals = []

        ideal_dihedrals = []

        for first_adjacent_atom in self.first_adjacent_atoms:

            for second_adjacent_atom in self.second_adjacent_atoms:

                if second_adjacent_atom > first_adjacent_atom:

                    dihedral = [first_adjacent_atom, self.first_trigonal_atom, self.second_trigonal_atom, second_adjacent_atom]

                    constraint = self.get_ideal_allene_dihedral(dihedral)

                    if constraint != None:

                        if (any([True if (given_dihedral == dihedral) else False for given_dihedral in self.dihedrals]) == False):
                            
                            dihedrals.append(dihedral)

                            ideal_dihedrals.append(constraint)
                    else:

                        return False
                    
        self.dihedrals += dihedrals

        self.ideal_dihedrals += ideal_dihedrals

        return True

    def add_allene_constraints(self):

        for fragment in self.fragment_indices:

            self.current_fragment = fragment

            if (len(self.current_fragment) == 3) & (self.check_elements()):

                if self.check_geometry():

                    if self.check_connectivity():

                        self.get_adjacent_atoms_to_allene_core()

                        self.find_dihedral_constraints()

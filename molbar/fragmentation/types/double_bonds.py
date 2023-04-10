import numpy as np
from molbar.helper.vector import Vector

class DoubleBondFragment:

    def add_double_bond_constraints(self):

        self.accepted_double_bonds = [sorted([dihedral[1], dihedral[2]]) for dihedral in self.dihedrals]

        self.fragment_indices += self.accepted_double_bonds

        for double_bond in self.double_bonds:

            if (sorted(double_bond) not in self.accepted_double_bonds) & (self.check_double_bond(double_bond)):

                self.fragment_indices.append(sorted(double_bond))
            
    def check_double_bond(self, double_bond):

        i = double_bond[0]

        j = double_bond[1]

        vsepr_condition = self.check_double_bond_geometry(i, j)

        if vsepr_condition == 0:

            return False

        elif vsepr_condition == 2:

            return True

        else:

            if self.get_double_bond_dihedral_constraints(i,j):

                self.accepted_double_bonds.append(double_bond)

                return True

            else:

                return False 

    def check_if_bond_in_ring(self, bond):

        for ring in self.rings:

            if (bond[0] in ring) & (bond[1] in ring):

                return True

        return False
    
    def check_atom_in_double_bond(self, i):

        for bond in self.double_bonds:

            if i in bond:

                return True
        return False

    def check_double_bond_geometry(self, i, j):

        ith_geometry_class = self.geometry_classes[i] in [
                "bent", "trigonal_planar", "t_shaped", "linear_cn2"]

        jth_geometry_class = self.geometry_classes[j] in [
                "bent", "trigonal_planar", "t_shaped", "linear_cn2"]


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

        new_dihedrals = []

        new_ideal_dihedrals = []

        for ith_adjacent_atom in ith_adjacent_atoms:

            for jth_adjacent_atom in jth_adjacent_atoms:

                if jth_adjacent_atom > ith_adjacent_atom:

                    dihedral = [ith_adjacent_atom, i, j, jth_adjacent_atom]

                else:
                        
                    dihedral = [jth_adjacent_atom, j, i, ith_adjacent_atom]

                real_dihedral = Vector(self.geometry[dihedral]).calculate_dihedral()

                deviations = {-180.0: np.abs(-180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral)}

                ideal_dihedral = min(deviations, key=deviations.get)

                abs_deviation = np.abs(ideal_dihedral-real_dihedral)
                
                if abs_deviation > 60.0:

                        return False

                if (any([True if (given_dihedral == dihedral) else False for given_dihedral in self.dihedrals]) == False):

                    new_dihedrals.append(dihedral)

                    new_ideal_dihedrals.append(ideal_dihedral)

        self.dihedrals += new_dihedrals

        self.ideal_dihedrals += new_ideal_dihedrals

        return True
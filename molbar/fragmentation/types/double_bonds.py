import numpy as np
from molbar.helper.vector import Vector

class DoubleBondFragment:

    def __init__(self) -> None:

        self.accepted_double_bonds = []

        self.add_double_bond_constraints()

        self.del_double_bond_fragment_variables()

    def del_double_bond_fragment_variables(self):
        
        del self.double_bond

    def add_double_bond_constraints(self):

        self.double_bond = []

        for double_bond in self.double_bonds:

            self.double_bond = sorted(double_bond)

            condition = self.check_double_bond()

            if condition:

                self.fragment_indices.append(sorted(double_bond))

        if "dihedrals" in self.pre_constraints.keys():
 
            for dihedral in self.pre_constraints["dihedrals"]:

                sorted_dihedral = sorted([dihedral[1], dihedral[2]])

                if sorted_dihedral not in self.fragment_indices:

                    self.fragment_indices.append(sorted_dihedral)

                if sorted_dihedral[0] in self.constrained_dihedrals.keys():

                    self.constrained_dihedrals[sorted_dihedral[0]] += [dihedral]

                else:

                    self.constrained_dihedrals[sorted_dihedral[0]] = [dihedral]

            

    def check_double_bond(self):

        i = self.double_bond[0]

        j = self.double_bond[1]

        vsepr_condition = self.check_double_bond_geometry(i, j)

        if vsepr_condition == 0:

            return False

        elif vsepr_condition == 2:

            return True

        else:

            dihedral_constraints = self.get_double_bond_dihedral_constraints(i,j)

            if len(dihedral_constraints) > 0:

                self.accepted_double_bonds.append(sorted(self.double_bond))

                if i in self.constrained_dihedrals.keys():

                    self.constrained_dihedrals[i] += dihedral_constraints

                else:

                    self.constrained_dihedrals[i] = dihedral_constraints

                return True

            else:

                return False 

    def check_if_bond_in_ring(self, i, j):

        for ring in self.rings:

            if (i in ring) & (j in ring):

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

        dihedrals = []

        for ith_adjacent_atom in ith_adjacent_atoms:

            for jth_adjacent_atom in jth_adjacent_atoms:

                real_dihedral = Vector(self.geometry[[ith_adjacent_atom, i, j, jth_adjacent_atom]]).calculate_dihedral()

                deviations = {-180.0: np.abs(-180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral)}

                ideal_dihedral = min(deviations, key=deviations.get)

                abs_deviation = np.abs(ideal_dihedral-real_dihedral)

                if abs_deviation > 90.0:

                        return []

                dihedrals.append([ith_adjacent_atom, i, j, jth_adjacent_atom, ideal_dihedral])

        return dihedrals
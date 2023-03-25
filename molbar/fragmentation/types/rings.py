import numpy as np
from molbar.helper.vector import Vector

class RingFragment:

    def __init__(self) -> None:

        self.add_all_ring_constraints()

        self.del_ring_fragment_variables()

    def del_ring_fragment_variables(self):

        del self.ring

        del self.current_dihedral_atoms

    def add_all_ring_constraints(self):

        self.ring = []

        self.current_dihedral_atoms = []

        for ith_ring, ring in enumerate(self.rings):      

            self.ring = ring

            self.ith_ring = ith_ring

            self.fragment_indices.append(ring)
            
            self.add_ring_constraint()

            self.add_adjacent_ring_atom_constraints()
    
    def add_ring_constraint(self):

        for i, ring_atom in enumerate(self.ring):

            self.current_dihedral_atoms = [self.ring[i-3], self.ring[i-2], self.ring[i-1], ring_atom]

            if self.ring[i-3] > self.ring[i]:

                 self.current_dihedral_atoms = [ring_atom, self.ring[i-1], self.ring[i-2], self.ring[i-3]]

            if self.check_ring_dihedral():

                self.dihedrals.append(self.current_dihedral_atoms)

                self.ideal_dihedrals.append(0.0)

            else:

                continue


    def add_adjacent_ring_atom_constraints(self):

        accepted_double_bond_atoms = set([atom for db in self.accepted_double_bonds for atom in db])

        for i, ring_atom in enumerate(self.ring):

            if ring_atom == 13:
                pass

            if ring_atom in accepted_double_bond_atoms:

                continue

            adjacent_non_ring_atom = [adjacent_atom for adjacent_atom in self.graph[ring_atom] if (adjacent_atom not in self.ring)]

            if (len(adjacent_non_ring_atom) == 1) & (self.geometry_classes[ring_atom] == "trigonal_planar"):

                adjacent_atom = adjacent_non_ring_atom[0]

                st_neigh_ring_atom = self.ring[i-1]

                try:

                    nd_neigh_ring_atom = self.ring[i+1]

                except IndexError:

                    nd_neigh_ring_atom = self.ring[0]

                self.add_single_adjacent_ring_atom_constraint(adjacent_atom, ring_atom, st_neigh_ring_atom, nd_neigh_ring_atom)

                self.add_single_adjacent_ring_atom_constraint(adjacent_atom, ring_atom, nd_neigh_ring_atom, st_neigh_ring_atom)

    def add_single_adjacent_ring_atom_constraint(self, i, j, k, l):

        if i < l:

            dihedral = [i, j, k, l]

        else:
                
            dihedral = [l, k, j, i]

        real_dihedral = Vector(self.geometry[dihedral]).calculate_dihedral()

        deviations = {-180.0: np.abs(-180.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral)}

        ideal_dihedral = min(deviations, key=deviations.get)

        if (any([True if (given_dihedral == dihedral) else False for given_dihedral in self.dihedrals]) == False):

            self.dihedrals.append(dihedral)

            self.ideal_dihedrals.append(ideal_dihedral)
     

    def check_ring_dihedral(self):

        condition1 = self.check_db_bond_for_ring_dihedral()

        condition2 = self.check_bond_for_ring_dihedral()

        #condition2 = self.check_angle_for_ring_dihedral()
        
        #condition3 = self.check_center_ring_atom_for_ring_dihedral()

        condition4 = (any([True if (given_dihedral == self.current_dihedral_atoms) else False for given_dihedral in self.dihedrals]) == False)

        if any([condition1, condition2, condition4]):

            return False

        else:

            return True


    def check_db_bond_for_ring_dihedral(self):

        bond1 = sorted(self.current_dihedral_atoms[0:2])

        bond2 = sorted(self.current_dihedral_atoms[1:3])

        bond3 = sorted(self.current_dihedral_atoms[2:4])

        if (bond1 in self.accepted_double_bonds) | (bond2 in self.accepted_double_bonds) | (bond3 in self.accepted_double_bonds):

            return True

        else:

            return False
        
    def check_bond_for_ring_dihedral(self):

        all_rings = []

        for i in range(4):

            ring_atom = self.current_dihedral_atoms[i]

            ith_ring_atom = self.ring.index(ring_atom)

            first_neighbour = self.ring[ith_ring_atom-1]

            if ith_ring_atom+1 < len(self.ring):

                second_neighbour = self.ring[ith_ring_atom+1]

            else:

                second_neighbour = self.ring[0]

            all_rings = []

            all_rings.append(self.get_atoms_rings(ring_atom))

            all_rings.append(self.get_atoms_rings(first_neighbour))

            all_rings.append(self.get_atoms_rings(second_neighbour))

            rings_union = [ring for rings in all_rings for ring in rings if ring != self.ith_ring]

            set_rings_union = set(rings_union)

            count_rings = np.array([rings_union.count(ring) for ring in set_rings_union])

            if any(count_rings > 2):

                return True

        return False

    def check_angle_for_ring_dihedral(self):

        angle1 = self.current_dihedral_atoms[0:3]

        angle2 = self.current_dihedral_atoms[1:]

        if (self.ring not in self.get_smallest_ring_of_atoms(angle1)) | (self.ring not in self.get_smallest_ring_of_atoms(angle2)):

            return True
        
        else:

            return False
        
    def check_center_ring_atom_for_ring_dihedral(self):

        atom1 = self.current_dihedral_atoms[1]

        atom2 = self.current_dihedral_atoms[2]

        if self.check_neighbour_atoms(atom1) & self.check_neighbour_atoms(atom2):

            return False
        
        else:

            return True


    def check_neighbour_atoms(self, atom):

        count = 0

        for adjacent_atom in self.graph[atom]:

            if self.check_atom_in_ring(adjacent_atom):

                count +=1 

        if count >= 3:

            return True
        
        else:

            return False



    def check_ring_fragment(self):

        len_ring = len(self.ring)

        if len_ring <= 12:

            return True

        else:

            return False


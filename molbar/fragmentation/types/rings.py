import numpy as np
from molbar.helper.vector import Vector

class RingFragment:

    def __init__(self, ring) -> None:

        self.ring = ring

        self.fragment_indices.append(ring)

        self.add_ring_constraint()

        self.add_adjacent_ring_atom_constraint()
        
    
    def add_ring_constraint(self):

        for i in range(len(self.ring)):

            ring_atom = self.ring[i]

            st_neigh_ring_atom = self.ring[i-1]

            nd_neigh_ring_atom = self.ring[i-2]

            rd_neigh_ring_atom = self.ring[i-3]

            real_dihedral = Vector(self.geometry[[rd_neigh_ring_atom, nd_neigh_ring_atom, st_neigh_ring_atom, ring_atom]]).calculate_dihedral()

            deviations = {-180.0: np.abs(-180.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 90.0: np.abs(90.0-real_dihedral), -90.0: np.abs(-90.0-real_dihedral)}

            ideal_dihedral = min(deviations, key=deviations.get)

            dihedral_constraint = [rd_neigh_ring_atom, nd_neigh_ring_atom, st_neigh_ring_atom, ring_atom, ideal_dihedral]

            if ring_atom in self.constrained_dihedrals.keys():

                existing_dihedrals = self.constrained_dihedrals[ring_atom]

                existing_dihedrals.append(dihedral_constraint)

                self.constrained_dihedrals[ring_atom] = existing_dihedrals

            else:

                self.constrained_dihedrals[ring_atom] = [dihedral_constraint]


    def add_adjacent_ring_atom_constraint(self):

        for i, ring_atom in enumerate(self.ring):

            adjacent_non_ring_atom = [adjacent_atom for adjacent_atom in self.graph[ring_atom] if (adjacent_atom not in self.ring)]

            if (len(adjacent_non_ring_atom) == 1) & (self.geometry_classes[ring_atom] == "trigonal_planar"):

                adjacent_atom = adjacent_non_ring_atom[0]

                st_neigh_ring_atom = self.ring[i-1]

                nd_neigh_ring_atom = self.ring[i-2]

                real_dihedral = Vector(self.geometry[[adjacent_atom, ring_atom, st_neigh_ring_atom, nd_neigh_ring_atom]]).calculate_dihedral()

                deviations = {-180.0: np.abs(-180.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 90.0: np.abs(90.0-real_dihedral), -90.0: np.abs(-90.0-real_dihedral)}

                ideal_dihedral = min(deviations, key=deviations.get)

                dihedral_constraint = [adjacent_atom, ring_atom, st_neigh_ring_atom, nd_neigh_ring_atom, ideal_dihedral]

                if ring_atom in self.constrained_dihedrals.keys():

                    self.constrained_dihedrals[ring_atom] += [dihedral_constraint]

                else:

                    self.constrained_dihedrals[ring_atom] = [dihedral_constraint]

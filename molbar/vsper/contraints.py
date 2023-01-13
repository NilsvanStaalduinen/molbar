
import os
import numpy as np
import json
from molbar.helper.vector import Vector

class Constraints:

    def __init__(self) -> None:

        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'ideal_geometries.json')) as json_file:

            self.ideal_geometries = json.load(json_file)

        self.constrained_angles = {}

        self.get_constraints()

        
    def get_constraints(self):

        for atom in range(self.n_atoms):

            adjacent_atoms = self.graph[atom]

            atom_rings = self.get_atoms_rings(atom)

            try:

                ideal_angles = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

                self.get_atomic_constraints(atom, adjacent_atoms, atom_rings, ideal_angles)

            except KeyError:

                continue

            


    def get_atomic_constraints(self, atom, adjacent_atoms, atom_rings, ideal_angles):

        constraints = []

        for i, first_adjacent_atom in enumerate(adjacent_atoms):

            for j, second_adjacent_atom in enumerate(adjacent_atoms):

                if j > i:

                    atoms = [first_adjacent_atom, atom, second_adjacent_atom]

                    adjacent_pair = [first_adjacent_atom, second_adjacent_atom ]

                    if len(atom_rings) == 0:

                        constraint = self.add_ring_free_atom_constraints(atoms, ideal_angles)

                    else:

                        adjacent_atoms_same_ring, adjacent_ring_atoms = self.check_adjacent_atoms_rings(adjacent_pair, atom_rings)
                        
                        n_ring_atoms = len(adjacent_ring_atoms)

                        if adjacent_atoms_same_ring:

                            shared_rings = [self.get_smallest_shared_ring(adjacent_ring_atoms, atom_rings)]

                        else:

                            shared_rings = [self.get_smallest_shared_ring([atom, adjacent_ring_atom], atom_rings) for adjacent_ring_atom in adjacent_ring_atoms]

                        if (adjacent_atoms_same_ring == True):

                            constraint = self.inner_ring_angle_constraints(atoms, shared_rings[0])

                        elif (adjacent_atoms_same_ring == False) & (n_ring_atoms == 2):

                            constraint = self.outer_2ring_angle_constraints(atoms, shared_rings, ideal_angles)

                        elif (adjacent_atoms_same_ring == False) & (n_ring_atoms == 1):

                            if len(adjacent_atoms) == 3:

                                constraint = self.outer_ring_angle_constraints_trigonal_planar(atoms,  shared_rings[0])

                            elif len(adjacent_atoms) == 4:

                                constraint = self.outer_ring_angle_constraints_tetrahedral(atoms,  shared_rings[0])

                            else:

                                constraint = self.add_ring_free_atom_constraints(atoms, ideal_angles)
                        else:

                            constraint = self.add_ring_free_atom_constraints(atoms, ideal_angles)

                    constraints.append(constraint)

            self.constrained_angles[atom] = constraints

                    
    def inner_ring_angle_constraints(self, atoms, ring):

        alpha = 180-360/len(ring)

        return atoms+ [alpha]

    def outer_2ring_angle_constraints(self, atoms, rings, ideal_angles):

        if len(self.graph[atoms[1]]) == 3:

            alpha1 = 180-360/len(rings[0])

            alpha2 = 180-360/len(rings[1])

            beta = 360.0 - alpha1 - alpha2

            return atoms + [beta]

        else:

            return self.add_ring_free_atom_constraints(atoms, ideal_angles)


    def outer_ring_angle_constraints_trigonal_planar(self, atoms, ring):

        alpha = 180-360/len(ring)

        beta = (360-alpha)/2

        return atoms+ [beta]

    def outer_ring_angle_constraints_tetrahedral(self, atoms, ring):

        alpha = 180-360/len(ring)

        alpha_rad = alpha*np.pi/180

        beta_rad = (2*np.pi-alpha_rad)/2

        gamma_rad = 0.5*109.5*np.pi/180

        r1 = (1.00000,0.00000,0.00000)

        r2 = (np.cos(beta_rad)*np.cos(gamma_rad),np.sin(beta_rad)*np.cos(gamma_rad),np.sin(gamma_rad))

        cos_theta = np.dot(r1, r2)

        sin_theta = np.linalg.norm(np.cross(r1, r2))

        theta_rad = np.arctan2(sin_theta, cos_theta)

        theta = 180.0 * theta_rad / np.pi

        return atoms + [theta]

    def add_ring_free_atom_constraints(self, atoms, ideal_angles):

        real_angle = Vector(self.geometry[atoms]).calculate_angle()

        smallest_deviation = np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])

        ideal_value = ideal_angles[smallest_deviation]
    
        return atoms + [ideal_value]








            


    
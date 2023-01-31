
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

        self.del_constraints_variables()

    def del_constraints_variables(self):

        del self.ideal_geometries

            
    def get_constraints(self):

        for atom in range(self.n_atoms):

            adjacent_atoms = self.graph[atom]

            try:

                ideal_angles = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

                self.get_atomic_constraints(atom, adjacent_atoms, ideal_angles)

            except KeyError:

                continue

            
    def get_atomic_constraints(self, atom, adjacent_atoms, ideal_angles):

        constraints = []

        for i, first_adjacent_atom in enumerate(adjacent_atoms):

            for j, second_adjacent_atom in enumerate(adjacent_atoms):

                if j > i:

                    atoms = [first_adjacent_atom, atom, second_adjacent_atom]

                    constraint = self.add_vsper_constraint(atoms, ideal_angles)

                    constraints.append(constraint)

            self.constrained_angles[atom] = constraints

                

    def add_vsper_constraint(self, atoms, ideal_angles):

        real_angle = Vector(self.geometry[atoms]).calculate_angle()

        smallest_deviation = np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])

        ideal_value = ideal_angles[smallest_deviation]
    
        return atoms + [ideal_value]








            


    
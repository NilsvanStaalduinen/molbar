
import os
import numpy as np
import json
from molbar.helper.vector import Vector

class Angles:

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

                ideal_values = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

                self.get_ideal_angles_for_atom(atom, adjacent_atoms, ideal_values)

            except KeyError:

                continue

            
    def get_ideal_angles_for_atom(self, atom, adjacent_atoms, ideal_angles):

        for i, first_adjacent_atom in enumerate(adjacent_atoms):

            for j, second_adjacent_atom in enumerate(adjacent_atoms):

                if j > i:

                    angle = [first_adjacent_atom, atom, second_adjacent_atom]

                    if (any([True if (given_angle == angle) else False for given_angle in self.angles]) == False):

                        ideal_angle = self.get_ideal_angle(angle, ideal_angles)

                        self.angles.append(angle)

                        self.ideal_angles.append(ideal_angle)


    def get_ideal_angle(self, angle, ideal_angles):

        real_angle = Vector(self.geometry[angle]).calculate_angle()

        smallest_deviation = np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])

        ideal_value = ideal_angles[smallest_deviation]
    
        return ideal_value








            


    
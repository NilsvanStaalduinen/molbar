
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

            self.get_atomic_constraints(atom)
        

    def get_atomic_constraints(self, atom):

        adjacent_atoms = self.graph[atom]

        ideal_angles = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

        atomic_constraints = []

        for i, first_adjacent_atom in enumerate(adjacent_atoms):

            for j, second_adjacent_atom in enumerate(adjacent_atoms):

                if j > i:

                    real_angle = Vector(self.geometry[[first_adjacent_atom, atom, second_adjacent_atom]]).calculate_angle()

                    smallest_deviation = np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])

                    ideal_value = ideal_angles[smallest_deviation]
                    
                    atomic_constraints.append([second_adjacent_atom, atom, first_adjacent_atom, ideal_value])

        self.constrained_angles[atom] = atomic_constraints 



            


    
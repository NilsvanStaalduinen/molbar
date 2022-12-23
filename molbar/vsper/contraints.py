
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

        real_angles = [Vector(self.geometry[[adjacent_atoms[i], atom, adjacent_atoms[i-1]]]).calculate_angle() for i in range(1, len(adjacent_atoms))]

        ideal_angles = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

        atomic_constraints = []

        for i, angle in enumerate(real_angles):

            smallest_deviation = np.argmin([np.abs(ideal_angle-angle) for ideal_angle in ideal_angles])

            ideal_value = ideal_angles[smallest_deviation]

            atomic_constraints.append([adjacent_atoms[i+1], atom, adjacent_atoms[i], ideal_value])

        self.constrained_angles[atom] = atomic_constraints 



            


    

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

        reference_atom = adjacent_atoms[0]

        remaining_atoms = adjacent_atoms[1:]

        real_angles = [Vector(self.geometry[[reference_atom, atom, remaining_atom]]).calculate_angle() for remaining_atom in remaining_atoms]

        ideal_angles = self.ideal_geometries[self.geometry_classes[atom]]["angles"]

        atomic_constraints = []

        for i, angle in enumerate(real_angles):

            smallest_deviation = np.argmin([np.abs(ideal_angle-angle) for ideal_angle in ideal_angles])

            ideal_value = ideal_angles[smallest_deviation]

            atomic_constraints.append([remaining_atoms[i], atom, reference_atom, ideal_value])

        self.constrained_angles[atom] = atomic_constraints 



            


    

import os
import numpy as np
import json
from molbar.helper.vector import Vector

class Angles:

    def get_angle_constraints(self):

        """
        Gets the ideal angles for the molecule.
        """
        # Get the ideal angles for the molecule.
        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'ideal_geometries.json')) as json_file:

            self.ideal_geometries = json.load(json_file)

        # Get the ideal angles for the molecule.
        for atom in range(self.n_atoms):
            # Get the adjacent atoms.
            adjacent_atoms = self.graph[atom]

            try:
                # Get the ideal angles for the atom.
                ideal_values = self.ideal_geometries[self.geometry_classes[atom]]["angles"]
                # Get the ideal angles for the atom.
                self.get_ideal_angles_for_atom(atom, adjacent_atoms, ideal_values)

            except KeyError:

                continue

        del self.ideal_geometries
            
    def get_ideal_angles_for_atom(self, atom, adjacent_atoms, ideal_angles):
        # Iterate over all adjacent atom combinations.
        for i, first_adjacent_atom in enumerate(adjacent_atoms):

            for j, second_adjacent_atom in enumerate(adjacent_atoms):

                if j > i:
                    # Define the angle.
                    angle = [first_adjacent_atom, atom, second_adjacent_atom]

                    if (any([True if (given_angle == angle) else False for given_angle in self.angles]) == False):
                        
                        # Get the ideal angle.
                        ideal_angle = self.get_ideal_angle(angle, ideal_angles)
                        # Append the angle to the list of angles.
                        self.angles.append(angle)
                        # Append the ideal angle to the list of ideal angles.
                        self.ideal_angles.append(ideal_angle)


    def get_ideal_angle(self, angle, ideal_angles):

        # Get the ideal angle.
        real_angle = Vector(self.geometry[angle]).calculate_angle()
        # Get the smallest deviation.
        smallest_deviation = np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])
        # Get the ideal value.
        ideal_value = ideal_angles[smallest_deviation]

        return ideal_value








            


    
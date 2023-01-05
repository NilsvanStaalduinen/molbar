import numpy as np
from molbar.helper.vector import Vector

class CartesianDistanceMatrix:

    def __init__(self, n_atoms, geometry) -> None:
        
        self.n_atoms = n_atoms

        self.geometry = geometry

        self.get_cartesian_distance_matrix()

    def get_cartesian_distance_matrix(self):

        self.inv_cart_distance_matrix = np.zeros((self.n_atoms, self.n_atoms))

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                if j > i:

                    ij_distance = Vector(self.geometry[[i,j]]).calculate_distance()

                    self.inv_cart_distance_matrix[i,j] += 1/ij_distance

                    self.inv_cart_distance_matrix[j,i] += 1/ij_distance

                if i == j:

                    self.inv_cart_distance_matrix[i,i] += 1.0
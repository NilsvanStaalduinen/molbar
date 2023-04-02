import numpy as np
from molbar.helper.vector import Vector

class CartesianDistanceMatrix:
    
    def get_cartesian_distance_matrix(self):
        """
        Calculates the inverse Cartesian distance matrix for the geometry attribute.
        """
        # Initialize the inverse Cartesian distance matrix with zeros.
        self.inv_cart_distance_matrix = np.zeros((self.n_atoms, self.n_atoms))
        
        # Loop over all pairs of atoms.
        for i in range(self.n_atoms):
            for j in range(i + 1, self.n_atoms):
                # Calculate the distance between atoms i and j using the Vector class.
                ij_distance = Vector(self.geometry[[i, j]]).calculate_distance()
                
                # Add the inverse distance to the matrix.
                self.inv_cart_distance_matrix[i, j] += 1 / ij_distance
                self.inv_cart_distance_matrix[j, i] += 1 / ij_distance
        
        # Add 1 to the diagonal of the matrix.
        np.fill_diagonal(self.inv_cart_distance_matrix, 1.0)
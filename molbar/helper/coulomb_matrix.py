import numpy as np
from molbar.helper.vector import Vector

class ColoumbMatrix:
    
    def get_coulomb_matrix(self, n_atoms, geometry):
        """
        Calculates Coulomb matrix for a given geometry.
        """
        # Initialize the inverse Cartesian distance matrix with zeros.
        c_matrix = np.zeros((n_atoms, n_atoms))
        
        # Loop over all pairs of atoms.
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                # Calculate the distance between atoms i and j using the Vector class.
                ij_distance = Vector(geometry[[i, j]]).calculate_distance()
                
                # Add the inverse distance to the matrix.
                c_matrix[i, j] += 1 / ij_distance
                c_matrix[j, i] += 1 / ij_distance

        return c_matrix
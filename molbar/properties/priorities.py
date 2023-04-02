import numpy as np
from scipy.stats import rankdata
from molbar.helper.rank import Rank

class Priorities:

    def calculate_priorities(self) -> np.ndarray:
        """
        Returns the priority of each atom based on the mass spheres around it. 

        Returns:
            np.ndarray: Array of priority values for each atom.
        """
        
        all_mass_spheres = []

        # Calculate the mass spheres for each atom
        for atom_idx in range(self.n_atoms):
            atomic_spheres = self.atomic_spheres(atom_idx)
            mass_spheres = [sorted([self.masses[k] for k in sphere], reverse=True) for sphere in atomic_spheres]
            all_mass_spheres.append(mass_spheres)
            
        # Calculate the mass spheres of same size
        mass_spheres_same_size = self.same_size_mass_spheres(all_mass_spheres)
        
        # Calculate the rank matrix
        rank_matrix = np.apply_along_axis(rankdata, axis=0, arr=mass_spheres_same_size, method="min")
        
        # Calculate the priorities based on the rank matrix
        priorities = Rank(rank_matrix).priorities
        self.priorities = priorities

        del self.distance_matrix


    def atomic_spheres(self, atom: int) -> list:
        """
        Constructs the atomic spheres around each atom based on atomic indices

        Args:
            atom (int): atomic index for which atomic spheres are to be obtained
        Returns:
            list: atomic spheres for atom, nth row -> atoms in molecule with distance n to atom.
        """        

        # Get the distances of all the atoms in the molecule from the given atom.

        distances = self.distance_matrix[atom]

        # Create the atomic spheres for the given atom.
        spheres = [[i for i in range(self.n_atoms) if distances[i] == value]
                   for value in np.unique(distances) if value != 9999999]

        # Update the atomic spheres based on the double and triple bonds.
        for i in range(len(spheres)-1):

            for double_bond in self.double_bonds:

                if ((double_bond[0] in spheres[i]) & (double_bond[1] in spheres[i+1])):

                    spheres[i+1].append(double_bond[1])

                if ((double_bond[1] in spheres[i]) & (double_bond[0] in spheres[i+1])):

                    spheres[i+1].append(double_bond[0])

            for triple_bond in self.triple_bonds:

                if ((triple_bond[0] in spheres[i]) & (triple_bond[1] in spheres[i+1])):

                    spheres[i+1] += 2 * [triple_bond[1]]

                if ((triple_bond[1] in spheres[i]) & (triple_bond[0] in spheres[i+1])):

                    spheres[i+1] += 2 * [triple_bond[0]]

        return spheres

    def same_size_mass_spheres(self, mass_spheres_for_each_atom: list) -> list:
        """
        Fills mass sphere matrix with zeros so that each mass sphere for each atom has the same size. 

        Args:
            mass_spheres_for_each_atom (list): mass spheres for each atom in molecule
        Returns:
            list: _description_
        """        

        max_number_of_spheres = 0

        for spheres in mass_spheres_for_each_atom:

            max_number_of_spheres = max(max_number_of_spheres, len(spheres))

        for spheres in mass_spheres_for_each_atom:

            spheres += [[0]] * (max_number_of_spheres - len(spheres))

        for n in range(max_number_of_spheres):

            max_number_of_sphere_atoms = 0

            for j in range(self.n_atoms):

                max_number_of_sphere_atoms = max(
                    max_number_of_sphere_atoms, len(mass_spheres_for_each_atom[j][n]))

            for j in range(self.n_atoms):

                new_sphere = mass_spheres_for_each_atom[j][n] + [0] * (
                    max_number_of_sphere_atoms - len(mass_spheres_for_each_atom[j][n]))

                mass_spheres_for_each_atom[j][n] = new_sphere

        final_mass_spheres = []

        for j in range(self.n_atoms):

            final_mass_spheres.append(
                [atom for sphere in mass_spheres_for_each_atom[j] for atom in sphere])
            
        return final_mass_spheres


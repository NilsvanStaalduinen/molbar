import numpy as np
from scipy.stats import rankdata
from molbar2.helper.rank import Rank

atomic_masses = {'X': 0, 'H': 1.008, 'D': 1.008, 'He': 4.003, 'Li': 6.941, 'Be': 9.012,
                 'B': 10.811, 'C': 12.011, 'N': 14.007, 'O': 15.999,
                 'F': 18.998, 'Ne': 20.180, 'Na': 22.990, 'Mg': 24.305,
                 'Al': 26.982, 'Si': 28.086, 'P': 30.974, 'S': 32.066,
                 'Cl': 35.453, 'Ar': 39.948, 'K': 39.098, 'Ca': 40.078,
                 'Sc': 44.956, 'Ti': 47.867, 'V': 50.942, 'Cr': 51.996,
                 'Mn': 54.938, 'Fe': 55.845, 'Co': 58.933, 'Ni': 58.693,
                 'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.631,
                 'As': 74.922, 'Se': 78.971, 'Br': 79.904, 'Kr': 84.798,
                 'Rb': 84.468, 'Sr': 87.62, 'Y': 88.906, 'Zr': 91.224,
                 'Nb': 92.906, 'Mo': 95.95, 'Tc': 98.907, 'Ru': 101.07,
                 'Rh': 102.906, 'Pd': 106.42, 'Ag': 107.868, 'Cd': 112.414,
                 'In': 114.818, 'Sn': 118.711, 'Sb': 121.760, 'Te': 126.7,
                 'I': 126.904, 'Xe': 131.294, 'Cs': 132.905, 'Ba': 137.328,
                 'La': 138.905, 'Ce': 140.116, 'Pr': 140.908, 'Nd': 144.243,
                 'Pm': 144.913, 'Sm': 150.36, 'Eu': 151.964, 'Gd': 157.25,
                 'Tb': 158.925, 'Dy': 162.500, 'Ho': 164.930, 'Er': 167.259,
                 'Tm': 168.934, 'Yb': 173.055, 'Lu': 174.967, 'Hf': 178.49,
                 'Ta': 180.948, 'W': 183.84, 'Re': 186.207, 'Os': 190.23,
                 'Ir': 192.217, 'Pt': 195.085, 'Au': 196.967, 'Hg': 200.592,
                 'Tl': 204.383, 'Pb': 207.2, 'Bi': 208.980, 'Po': 208.982,
                 'At': 209.987, 'Rn': 222.081, 'Fr': 223.020, 'Ra': 226.025,
                 'Ac': 227.028, 'Th': 232.038, 'Pa': 231.036, 'U': 238.029, }


class MassSpheres:
    """
    A class to represent the mass spheres for each atom in a molecule to prioritize each atom. 

    Args:
        _atoms (np.ndarray): list of atoms (n_atoms)
        _n_atoms (int): number of atoms
        _cn_matrix (np.ndarray): coordination matrix (n_atoms, n_atoms)
        _distance_matrix (np.ndarray): distance matrix (n_atoms, n_atoms)
        _double_bonds (list): list of double bond partners (2, n_double_bonds)
        _triple_bonds (list): list of triple bond partners (2, n_triple_bonds)

    Methods:

    """

    def __init__(self, atoms: np.ndarray, n_atoms: int, cn_matrix: np.ndarray, distance_matrix: np.ndarray, double_bonds: list, triple_bonds: list):
        """
        Constructs all the necassary attributes for the MassSpheres object. 

        Args:
            atoms (np.ndarray): list of atoms (n_atoms)
            n_atoms (int): number of atoms
            cn_matrix (np.ndarray): coordination matrix (n_atoms, n_atoms)
            distance_matrix (np.ndarray): distance matrix (n_atoms, n_atoms)
            double_bonds (list): list of double bond partners (2, n_double_bonds)
            triple_bonds (list): list of triple bond partners (2, n_triple_bonds)
        """

        self._atoms = atoms

        self._n_atoms = n_atoms

        self._cn_matrix = cn_matrix

        self._distance_matrix = distance_matrix

        self._double_bonds = double_bonds

        self._triple_bonds = triple_bonds

    def atomic_spheres(self, atom: int) -> list:
        """
        Constructs the atomic spheres around each atom based on atomic indices

        Args:
            atom (int): atomic index for which atomic spheres are to be obtained
        Returns:
            list: atomic spheres for atom, nth row -> atoms in molecule with distance n to atom.
        """        

        distances = self._distance_matrix[atom]

        spheres = [[i for i in range(self._n_atoms) if distances[i] == value]
                   for value in np.unique(distances) if value != 9999999]

        for i in range(len(spheres)-1):

            for double_bond in self._double_bonds:

                if ((double_bond[0] in spheres[i]) & (double_bond[1] in spheres[i+1])):

                    spheres[i+1].append(double_bond[1])

                if ((double_bond[1] in spheres[i]) & (double_bond[0] in spheres[i+1])):

                    spheres[i+1].append(double_bond[0])

            for triple_bond in self._triple_bonds:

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

            for j in range(self._n_atoms):

                max_number_of_sphere_atoms = max(
                    max_number_of_sphere_atoms, len(mass_spheres_for_each_atom[j][n]))

            for j in range(self._n_atoms):

                new_sphere = mass_spheres_for_each_atom[j][n] + [0] * (
                    max_number_of_sphere_atoms - len(mass_spheres_for_each_atom[j][n]))

                mass_spheres_for_each_atom[j][n] = new_sphere

        final_mass_spheres = []

        for j in range(self._n_atoms):

            final_mass_spheres.append(
                [atom for sphere in mass_spheres_for_each_atom[j] for atom in sphere])

        return final_mass_spheres

    def get_ranking(self) -> np.ndarray:
        """
        Returns priority of each atom based on mass spheres around this atom. 

        Returns:
            np.ndarray: _description_
        """        

        all_mass_spheres = []

        for j in range(self._n_atoms):

            atomic_spheres = self.atomic_spheres(j)

            mass_spheres_unsorted = [[atomic_masses[self._atoms[k]]
                                      for k in sphere] for sphere in atomic_spheres]

            mass_spheres = [sorted(sphere, reverse=True)
                            for sphere in mass_spheres_unsorted]

            all_mass_spheres.append(mass_spheres)
            
        mass_spheres_of_same_size = self.same_size_mass_spheres(
            all_mass_spheres)

        ranked_mass_spheres = np.array(
            rankdata(mass_spheres_of_same_size, method="min", axis=0))


        rank = Rank(ranked_mass_spheres).get_ranking()

        return rank

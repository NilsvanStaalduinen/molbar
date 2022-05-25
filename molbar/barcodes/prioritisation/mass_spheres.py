from itertools import combinations_with_replacement
from math import comb
from typing import final

from sklearn.metrics import adjusted_mutual_info_score
from molecules.molecule import Molecule
from molecules.molecular_graph import MolecularGraph
from scipy.stats import rankdata
from barcodes.prioritisation.rank import Rank
import numpy as np
import sys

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

    def __init__(self, molecule: Molecule, center_atoms: list, adjacent_atoms: list):

        self._molecule = molecule

        self._center_atoms = center_atoms

        self._adjacent_atoms = adjacent_atoms

        cn_matrix_wo_center_atoms = self._molecule.cn_matrix.copy()

        for i in center_atoms:

            cn_matrix_wo_center_atoms[i] = 0

            cn_matrix_wo_center_atoms[:,i] = 0

        self._distance_matrix = MolecularGraph(cn_matrix_wo_center_atoms).distance_matrix

        self.mass_spheres = self.mass_spheres()

        ranks_of_spheres = np.array(
            rankdata(self.mass_spheres, method="min", axis=0))

        self.rank = Rank(ranks_of_spheres).rank

    def atomic_spheres(self, j:int):

        distances = self._distance_matrix[j]

        spheres = [[i for i in range(self._molecule.n_atoms) if distances[i] == value]
                              for value in np.unique(distances) if value != 9999999]

        final_spheres = [spheres[0]]
        
        for k in range(1, len(spheres)):

            kth_sphere = spheres[k].copy()

            kth_minus1_sphere = spheres[k-1]

            final_sphere = kth_sphere.copy()
            
            for atom_kth_sphere in kth_sphere:

                atom_bonded_to = self._molecule.graph[atom_kth_sphere]
                
                for bonding_partner in np.intersect1d(atom_bonded_to, kth_minus1_sphere):

                    if np.array([(sorted([atom_kth_sphere, bonding_partner]) == db).all() for db in self._molecule.double_bonds]).any():

                        final_sphere.append(atom_kth_sphere)

                    elif np.array([(sorted([atom_kth_sphere, bonding_partner]) == tb).all() for tb in self._molecule.triple_bonds]).any():

                        final_sphere.append(atom_kth_sphere)

                        final_sphere.append(atom_kth_sphere)
    
            final_spheres.append(final_sphere)

        return final_spheres

    def same_size_mass_spheres(self, mass_spheres_of_bonded_atoms):

        max_number_of_spheres = 0

        for spheres in mass_spheres_of_bonded_atoms:

            max_number_of_spheres = max(max_number_of_spheres, len(spheres))

        for spheres in mass_spheres_of_bonded_atoms:

            spheres += [[0]] * (max_number_of_spheres - len(spheres))

        for n in range(max_number_of_spheres):

            max_number_of_sphere_atoms = 0

            for j in range(len(self._adjacent_atoms)):

                max_number_of_sphere_atoms = max(
                    max_number_of_sphere_atoms, len(mass_spheres_of_bonded_atoms[j][n]))

            for j in range(len(self._adjacent_atoms)):

                new_sphere = mass_spheres_of_bonded_atoms[j][n] + [0] * (
                    max_number_of_sphere_atoms - len(mass_spheres_of_bonded_atoms[j][n]))

                mass_spheres_of_bonded_atoms[j][n] = new_sphere

        final_mass_spheres = []

        for j in range(len(self._adjacent_atoms)):

            final_mass_spheres.append(
                [atom for sphere in mass_spheres_of_bonded_atoms[j] for atom in sphere])

        return final_mass_spheres

    def mass_spheres(self) -> np.ndarray:

        all_mass_spheres = []

        for j in self._adjacent_atoms:

            atomic_spheres = self.atomic_spheres(j)

            mass_spheres_unsorted = [[atomic_masses[self._molecule.atoms[k]] for k in sphere] for sphere in atomic_spheres]

            mass_spheres = [sorted(sphere, reverse=True) for sphere in mass_spheres_unsorted]

            all_mass_spheres.append(mass_spheres)

        return self.same_size_mass_spheres(all_mass_spheres)




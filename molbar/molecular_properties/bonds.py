import numpy as np
import itertools
import networkx as nx
from collections import Counter
from molbar.molecular_properties.coordination import Coordination
import sys
import time

atomic_valences = {'H': [0], 'D': [0], 'He': [0],
     'Li': [0], 'Be': [0], 'B': [3,4], 'C': [4], 'N': [3,4], 'O': [2,1], 'F': [1], 'Ne': [0],
     'Na': [0], 'Mg': [0], 'Al': [3,4], 'Si': [4], 'P': [5,3], 'S': [6,3,2], 'Cl': [0], 'Ar': [0],
     'K': [0], 'Ca': [0], 'Sc': [0], 'Ti': [0], 'V': [0], 'Cr': [0], 'Mn': [0], 'Fe': [0], 'Co': [0], 'Ni': [0], 'Cu': [0], 'Zn': [0], 'Ga': [0], 'Ge': [0], 'As': [0], 'Se': [0], 'Br': [0], 'Kr': [0],
     'Rb': [0], 'Sr': [0], 'Y': [0], 'Zr': [0], 'Nb': [0], 'Mo': [0], 'Tc': [0], 'Ru': [0], 'Rh': [0], 'Pd': [0], 'Ag': [0], 'Cd': [0], 'In': [0], 'Sn': [0], 'Sb': [0], 'Te': [0], 'I':  [0], 'Xe': [0],
     'Cs': [0], 'Ba': [0],
     'La': [0], 'Ce': [0], 'Pr': [0], 'Nd': [0], 'Pm': [0], 'Sm': [0], 'Eu': [0], 'Gd': [0], 'Tb': [0], 'Dy': [0], 'Ho': [0], 'Er': [0], 'Tm': [0], 'Yb': [0], 'Lu': [0],
     'Hf': [0], 'Ta': [0], 'W': [0], 'Re': [0], 'Os': [0], 'Ir': [0], 'Pt': [0], 'Au': [0], 'Hg': [0], 'Tl': [0], 'Pb': [0], 'Bi': [0], 'Po': [0], 'At': [0], 'Rn': [0],
     'Fr': [0], 'Ra': [0],
     'Ac': [0], 'Th': [0], 'Pa': [0], 'U': [0], 'Np': [0], 'Pu': [0], 'Am': [0], 'Cm': [0], 'Bk': [0], 'Cf': [0], 'Es': [0], 'Fm': [0], 'Md': [0], 'No': [0], 'Lr': [0],
     'Rf': [0], 'Db': [0], 'Sg': [0], 'Bh': [0], 'Hs': [0], 'Mt': [0], 'Ds': [0], 'Rg': [0], 'Cn': [0], 'Nh': [0], 'Fl': [0], 'Mc': [0], 'Lv': [0], 'Ts': [0], 'Og': [0]}


class Bonds:

    def __init__(self, n_atoms: int, geometry: np.ndarray, atoms: np.ndarray, metall_indices: list) -> None:

        self._n_atoms = n_atoms

        self._geometry = geometry

        self._atoms = atoms

        self._metall_indices = metall_indices

    
    def get_properties(self):

        self.cn_matrix = Coordination(self._geometry, self._atoms).calculate_coordination_number_matrix()

        self.cn_valences = list(self.cn_matrix.sum(axis=1))

        self._combinations_of_valences = self.get_combinations_of_valences()

        self.get_bond_orders_for_all_valences()

        self.get_multi_bonds()

        #self.detect_aromaticity()

        return self.cn_matrix, self.double_bonds, self.triple_bonds


    def get_multi_bonds(self):

        double_bonds_unsorted = np.argwhere(self.final_matrix == 2)

        triple_bonds_unsorted = np.argwhere(self.final_matrix == 3)

        self.double_bonds = [list(db) for db in set(tuple(sorted(db)) for db in double_bonds_unsorted)]

        self.triple_bonds = [list(tb) for tb in set(tuple(sorted(db)) for db in triple_bonds_unsorted)]
        
    def get_combinations_of_valences(self):

        all_possible_valences = []

        for i, (atom, cn_valence) in enumerate(zip(self._atoms, self.cn_valences)):

            possible_valence_for_atom = [valence if valence >= cn_valence else cn_valence for valence in atomic_valences[atom]]

            all_possible_valences.append(possible_valence_for_atom)

        return itertools.product(*all_possible_valences)        


    def get_bond_orders_for_all_valences(self):

        self.best_bo_matrices = []

        self.best_bo_matrix_sum = 0

        for valence in self._combinations_of_valences:

            self.get_bond_orders_for_valence(valence)

        final_matrix = np.zeros((self._n_atoms, self._n_atoms))

        for i in range(self._n_atoms):
            
            for j in range(self._n_atoms):

               final_matrix[i,j] += np.max([matrix[i, j] for matrix in self.best_bo_matrices])
    
        self.final_matrix = final_matrix

    def get_bond_orders_for_valence(self, valence):

        unsaturated_atoms, degree_unsaturation = self.get_unsaturated_atoms(valence, self.cn_valences)

        no_unsaturated_atoms = (len(unsaturated_atoms) == 0)

        if no_unsaturated_atoms:

            healthy_bo_matrix = self.check_bo_matrix(self.cn_matrix, valence)

        else:

            healthy_bo_matrix = None

        if no_unsaturated_atoms and healthy_bo_matrix:

            return self.cn_matrix

        unsaturated_pairs = self.get_unsaturated_pairs(unsaturated_atoms)
        
        for pairs in unsaturated_pairs:
                
            bo_matrix = self.get_bo_matrix(unsaturated_atoms, degree_unsaturation, valence, pairs)

            #healthy_bo_matrix = self.check_bo_matrix(bo_matrix, valence, degree_unsaturation)

            #if healthy_bo_matrix:

            #    self.best_bo_matrix = bo_matrix

            #    return

            if (bo_matrix.sum() > self.best_bo_matrix_sum) & self.check_valence(bo_matrix, valence):

                self.best_bo_matrices = [bo_matrix.copy()]

                self.best_bo_matrix_sum = bo_matrix.sum()

            elif (bo_matrix.sum() == self.best_bo_matrix_sum) & self.check_valence(bo_matrix, valence):

                self.best_bo_matrices.append(bo_matrix.copy())


    def get_bo_matrix(self, unsaturated_atoms, degree_unsaturation, valence, pairs):

        bo_matrix = self.cn_matrix.copy()

        old_degree_unsaturation = []

        while old_degree_unsaturation != degree_unsaturation:

            for i, j in pairs:

                bo_matrix[i,j] += 1

                bo_matrix[j,i] += 1

            summed_bond_orders = np.array(bo_matrix.sum(axis=1))

            old_degree_unsaturation = degree_unsaturation.copy()

            unsaturated_atoms, degree_unsaturation = self.get_unsaturated_atoms(valence, summed_bond_orders)

            try:

                pairs = self.get_unsaturated_pairs(unsaturated_atoms)[0]

            except IndexError:

                return bo_matrix

        return bo_matrix

    def get_unsaturated_atoms(self, valence, atom_matrix_valences):

        unsaturated_atoms = []

        degree_unsaturation = {}

        for i, (atom_valence, atom_matrix_valence) in enumerate(zip(valence, atom_matrix_valences)):

            if not atom_valence - atom_matrix_valence > 0:

                continue

            unsaturated_atoms.append(i)

            degree_unsaturation[i] = (atom_valence-atom_matrix_valence)

        return unsaturated_atoms, degree_unsaturation

    def get_unsaturated_pairs(self, unsaturated_atoms):

        unsaturated_bonds = []

        for i, j in enumerate(unsaturated_atoms):

            for k in unsaturated_atoms[i+1:]:

                if self.cn_matrix[j, k] == 1:

                    unsaturated_bonds.append(tuple(sorted([j,k])))

        unsaturated_pairs = []

        for i in range(len(unsaturated_bonds)):

            G = nx.Graph()

            G.add_edges_from([unsaturated_bonds[i]], weight=2.0)

            G.add_edges_from([bond for j, bond in enumerate(unsaturated_bonds) if i != j], weight=1.0)

            unsaturated_pairs.append(list(nx.max_weight_matching(G)))
   
        sorted_unsaturated_pairs = list(unsaturated_pairs for unsaturated_pairs,_ in itertools.groupby(unsaturated_pairs))

        return sorted_unsaturated_pairs


    def check_bo_matrix(self, bo_matrix, valence, degree_unsaturation):

        if not self.check_valence(bo_matrix, valence):

            return False

        first_condition = (bo_matrix-self.cn_matrix).sum() == sum(degree_unsaturation)

        #second_condition = 

        return first_condition


    def check_valence(self, bo_matrix, valence):

        sum_bond_orders_per_atom = list(bo_matrix.sum(axis=1))

        for atom_valence, sum_bond_orders in zip(valence, sum_bond_orders_per_atom):

            if sum_bond_orders > atom_valence:
                
                return False

        return True


import itertools
import networkx as nx
import numpy as np

atomic_valences = {'H': [0], 'D': [0], 'He': [0],
                   'Li': [0], 'Be': [0], 'B': [3, 4], 'C': [4], 'N': [3, 4], 'O': [2, 1], 'F': [1], 'Ne': [0],
                   'Na': [0], 'Mg': [0], 'Al': [3, 4], 'Si': [4], 'P': [5, 3], 'S': [6, 3, 2], 'Cl': [0], 'Ar': [0],
                   'K': [0], 'Ca': [0], 'Sc': [0], 'Ti': [0], 'V': [0], 'Cr': [0], 'Mn': [0], 'Fe': [0], 'Co': [0], 'Ni': [0], 'Cu': [0], 'Zn': [0], 'Ga': [0], 'Ge': [0], 'As': [0], 'Se': [0], 'Br': [0], 'Kr': [0],
                   'Rb': [0], 'Sr': [0], 'Y': [0], 'Zr': [0], 'Nb': [0], 'Mo': [0], 'Tc': [0], 'Ru': [0], 'Rh': [0], 'Pd': [0], 'Ag': [0], 'Cd': [0], 'In': [0], 'Sn': [0], 'Sb': [0], 'Te': [0], 'I':  [0], 'Xe': [0],
                   'Cs': [0], 'Ba': [0],
                   'La': [0], 'Ce': [0], 'Pr': [0], 'Nd': [0], 'Pm': [0], 'Sm': [0], 'Eu': [0], 'Gd': [0], 'Tb': [0], 'Dy': [0], 'Ho': [0], 'Er': [0], 'Tm': [0], 'Yb': [0], 'Lu': [0],
                   'Hf': [0], 'Ta': [0], 'W': [0], 'Re': [0], 'Os': [0], 'Ir': [0], 'Pt': [0], 'Au': [0], 'Hg': [0], 'Tl': [0], 'Pb': [0], 'Bi': [0], 'Po': [0], 'At': [0], 'Rn': [0],
                   'Fr': [0], 'Ra': [0],
                   'Ac': [0], 'Th': [0], 'Pa': [0], 'U': [0], 'Np': [0], 'Pu': [0], 'Am': [0], 'Cm': [0], 'Bk': [0], 'Cf': [0], 'Es': [0], 'Fm': [0], 'Md': [0], 'No': [0], 'Lr': [0],
                   'Rf': [0], 'Db': [0], 'Sg': [0], 'Bh': [0], 'Hs': [0], 'Mt': [0], 'Ds': [0], 'Rg': [0], 'Cn': [0], 'Nh': [0], 'Fl': [0], 'Mc': [0], 'Lv': [0], 'Ts': [0], 'Og': [0]}


atomic_valence_electrons = {'H': 1, 'D': 1, 'He': 2,
                            'Li': 1, 'Be': 2, 'B': 3, 'C': 4, 'N': 5, 'O': 6, 'F': 7, 'Ne': 8,
                            'Na': 1, 'Mg': 2, 'Al': 3, 'Si': 4, 'P': 5, 'S': 6, 'Cl': 7, 'Ar': 8,
                            'K': 1, 'Ca': 2, 'Sc': 3, 'Ti': 4, 'V': 5, 'Cr': 6, 'Mn': 7, 'Fe': 8, 'Co': 9, 'Ni': 10, 'Cu': 11, 'Zn': 12, 'Ga': 3, 'Ge': 4, 'As': 5, 'Se': 6, 'Br': 7, 'Kr': 8,
                            'Rb': 1, 'Sr': 2, 'Y': 3, 'Zr': 4, 'Nb': 5, 'Mo': 6, 'Tc': 7, 'Ru': 8, 'Rh': 9, 'Pd': 10, 'Ag': 11, 'Cd': 12, 'In': 3, 'Sn': 4, 'Sb': 5, 'Te': 6, 'I':  7, 'Xe': 8,
                            'Cs': 1, 'Ba': 2,
                            'La': 3, 'Ce': 4, 'Pr': 5, 'Nd': 6, 'Pm': 7, 'Sm': 8, 'Eu': 9, 'Gd': 10, 'Tb': 11, 'Dy': 12, 'Ho': 13, 'Er': 14, 'Tm': 15, 'Yb': 16, 'Lu': 17,
                            'Hf': 4, 'Ta': 5, 'W': 6, 'Re': 7, 'Os': 8, 'Ir': 9, 'Pt': 10, 'Au': 11, 'Hg': 12, 'Tl': 3, 'Pb': 4, 'Bi': 5, 'Po': 6, 'At': 7, 'Rn': 8,
                            'Fr': 1, 'Ra': 2,
                            'Ac': 3, 'Th': 4, 'Pa': 5, 'U': 6, 'Np': 7, 'Pu': 8, 'Am': 9, 'Cm': 10, 'Bk': 11, 'Cf': 12, 'Es': 13, 'Fm': 14, 'Md': 15, 'No': 16, 'Lr': 17,
                            'Rf': 4, 'Db': 5, 'Sg': 6, 'Bh': 7, 'Hs': 8, 'Mt': 9, 'Ds': 10, 'Rg': 11, 'Cn': 12, 'Nh': 3, 'Fl': 4, 'Mc': 5, 'Lv': 6, 'Ts': 7, 'Og': 8}

class BondOrderDetection:

    def __init__(self, fragment, cn_matrix, atoms) -> None:

        self.fragment = list(fragment)

        self.n_unsaturated_atoms = len(self.fragment)

        self.adjacent_saturated_atoms = list(set([x[0] for i in self.fragment for x in np.argwhere(cn_matrix[i] == 1) if x[0] not in self.fragment]))

        self.all_atoms =  np.array(self.fragment + self.adjacent_saturated_atoms)

        self.n_fragment_atoms = len(self.all_atoms)

        self.cn_matrix = cn_matrix[np.ix_(self.all_atoms, self.all_atoms)]

        self.cn_valences = list(self.cn_matrix.sum(axis=1))

        self._atomic_valences = atomic_valences

        self._atomic_valence_electrons = atomic_valence_electrons

        self.atoms = atoms[self.all_atoms]

        self.collect_bond_orders()

        self.del_bond_variables()


    def del_bond_variables(self):

        del self.best_bo_charge
        
        del self.best_bo_matrices
        
        del self.best_bo_matrix_sum
        
        del self.cn_valences
        
        del self._atomic_valence_electrons
        
        del self._atomic_valences
        
        del self._combinations_of_valences
        
        del self.final_matrix


    def collect_bond_orders(self) -> tuple:
        """
        Collects coordination matrix, list of double bond and triple bonds.
        """

        self._combinations_of_valences = self.get_combinations_of_valences()

        self.get_bond_orders_for_all_valences()

        self.get_multi_bonds()

    def get_multi_bonds(self) -> None:
        """
        Goes through final bond order matrix and collects double and triple bonds.
        """

        single_bonds_unsorted = np.argwhere(self.final_matrix == 1)

        double_bonds_unsorted = np.argwhere(self.final_matrix == 2)

        triple_bonds_unsorted = np.argwhere(self.final_matrix == 3)

        self.single_bonds = [self.all_atoms[list(sb)].tolist() for sb in set(
            tuple(sorted(sb)) for sb in single_bonds_unsorted)]

        self.double_bonds = [self.all_atoms[list(db)].tolist() for db in set(
            tuple(sorted(db)) for db in double_bonds_unsorted)]

        self.triple_bonds = [self.all_atoms[list(tb)].tolist() for tb in set(
            tuple(sorted(db)) for db in triple_bonds_unsorted)]

    def get_combinations_of_valences(self):
        """
        Checks for each which valences are possible (valence must be greater than actual coordination number) and creates itertools.product
        representing all atomic valence combinations.

        Returns:
            itertools.product: all atomic valence combinations
        """

        all_possible_valences = []

        for i, atom, cn_valence in zip(range(self.n_fragment_atoms), self.atoms, self.cn_valences):

            possible_valences = self._atomic_valences[atom]

            if  (i < self.n_unsaturated_atoms) & (0 not in self._atomic_valences[atom]) & (cn_valence <= max(possible_valences)):

                possible_valence_for_atom = [
                    valence for valence in self._atomic_valences[atom] if valence >= cn_valence]

            else:

                possible_valence_for_atom = [cn_valence]

            all_possible_valences.append(possible_valence_for_atom)

        return itertools.product(*all_possible_valences)

    def get_bond_orders_for_all_valences(self):
        """
        Goes through all possible atomic valence combinations and determines the bond orders matrices that maximizes the number of multiple bonds and minimizes the atomic charges.
        """

        self.best_bo_matrices = []

        self.best_bo_matrix_sum = 0

        self.best_bo_charge = 999999

        self.best_total_charge = 999999

        for valence in self._combinations_of_valences:

            self.get_bond_orders_for_valence(valence)

        final_matrix = np.zeros((self.n_fragment_atoms, self.n_fragment_atoms))

        for i in range(self.n_fragment_atoms):

            for j in range(self.n_fragment_atoms):

                final_matrix[i, j] += np.max([matrix[i, j]
                                             for matrix in self.best_bo_matrices])

        self.final_matrix = final_matrix

    def get_bond_orders_for_valence(self, valence: list) -> None:
        """
        For a given valence, determines the best bond order matrices that maximizes the number of multiple bonds and minimizes the atomic charges.

        Args:
            valence (list): list of atomic valences.

        Returns:
            None: nothing
        """

        unsaturated_atoms, degree_unsaturation = self.get_unsaturated_atoms(
            valence, self.cn_valences)

        no_unsaturated_atoms = (len(unsaturated_atoms) == 0)

        if no_unsaturated_atoms:

            healthy_bo_matrix = self.check_bo_matrix(
                self.cn_matrix, valence, degree_unsaturation)

        else:

            healthy_bo_matrix = None

        if no_unsaturated_atoms and healthy_bo_matrix:

            self.best_bo_matrices = [self.cn_matrix.copy()]

            self.best_bo_matrix_sum = self.cn_matrix.sum()

            self.best_bo_charge = 0

            return

        unsaturated_pairs = self.get_unsaturated_pairs(unsaturated_atoms)

        for pairs in unsaturated_pairs:

            bo_matrix = self.get_bo_matrix(
                unsaturated_atoms, degree_unsaturation, valence, pairs)

            total_charge, total_abs_charge = self.get_total_charge(bo_matrix)

            if (bo_matrix.sum() >= self.best_bo_matrix_sum) & self.check_valence(bo_matrix, valence) & (total_abs_charge < self.best_bo_charge):

                self.best_bo_matrices = [bo_matrix.copy()]

                self.best_bo_matrix_sum = bo_matrix.sum()

                self.best_bo_charge = total_abs_charge

            elif (bo_matrix.sum() == self.best_bo_matrix_sum) & self.check_valence(bo_matrix, valence) & (total_abs_charge == self.best_bo_charge):

                self.best_bo_matrices.append(bo_matrix.copy())

    def get_bo_matrix(self, unsaturated_atoms: list, degree_unsaturation: list, valence: list, pairs: list) -> np.ndarray:
        """
        For a given set of unsaturated atoms and their degree of unsaturation as well a predetermined set of pairs of adjacent unsaturated atoms, 
        build up the bond order matrix by increasing the bond order for the pairs of adjacent unsaturated atoms until no unsaturated atoms are left or the degree of unsaturation is constant.

        Args:
            unsaturated_atoms (list): list of unsaturated atoms
            degree_unsaturation (list): degree of unsaturation for all atoms.
            valence (list): atomic valences
            pairs (list): pairs of adjacent unsaturated atoms.

        Returns:
            np.ndarray: bond order matrix
        """

        bo_matrix = self.cn_matrix.copy()

        old_degree_unsaturation = []

        while old_degree_unsaturation != degree_unsaturation:

            for i, j in pairs:

                bo_matrix[i, j] += 1

                bo_matrix[j, i] += 1

            summed_bond_orders = np.array(bo_matrix.sum(axis=1))

            old_degree_unsaturation = degree_unsaturation.copy()

            unsaturated_atoms, degree_unsaturation = self.get_unsaturated_atoms(
                valence, summed_bond_orders)

            try:

                pairs = self.get_unsaturated_pairs(unsaturated_atoms)[0]

            except IndexError:

                return bo_matrix

        return bo_matrix

    def get_unsaturated_atoms(self, valence: list, atom_matrix_valences: np.ndarray) -> tuple:
        """
        Based on the theoretical allowed valence and the actual valence in the current bond order matrix,
        determines the unsaturated atoms and their degree of unsaturation.

        Args:
            valence (list): atomic valences
            atom_matrix_valences (np.ndarray): actual valences of bond order matrix (sum of all bond orders an atom is involved in)

        Returns:
            list: list of unsaturated atoms
            dict: degree of unsaturation for each atom with atom index as key. 
        """

        unsaturated_atoms = []

        degree_unsaturation = {}

        for i, (atom_valence, atom_matrix_valence) in enumerate(zip(valence, atom_matrix_valences)):

            if not atom_valence - atom_matrix_valence > 0:

                continue

            unsaturated_atoms.append(i)

            degree_unsaturation[i] = (atom_valence-atom_matrix_valence)

        return unsaturated_atoms, degree_unsaturation

    def get_unsaturated_pairs(self, unsaturated_atoms: list):
        """
        Determines all possible combinations of adjacent unsaturated atom pairs where each atom is only involved in one pair for each combination. 

        Args:
            unsaturated_atoms (list): list of unsaturated atoms.

        Returns:
            list: all possible combinations of adjacent unsaturated atom pairs
        """

        unsaturated_bonds = []

        for i, j in enumerate(unsaturated_atoms):

            for k in unsaturated_atoms[i+1:]:

                if self.cn_matrix[j, k] == 1:

                    unsaturated_bonds.append(tuple(sorted([j, k])))

        unsaturated_pairs = []

        for i in range(len(unsaturated_bonds)):

            G = nx.Graph()

            G.add_edges_from([unsaturated_bonds[i]], weight=2.0)

            G.add_edges_from([bond for j, bond in enumerate(
                unsaturated_bonds) if i != j], weight=1.0)

            unsaturated_pairs.append(list(nx.max_weight_matching(G)))

        sorted_unsaturated_pairs = list(
            unsaturated_pairs for unsaturated_pairs, _ in itertools.groupby(unsaturated_pairs))

        return sorted_unsaturated_pairs

    def get_atomic_charge(self, atom: str, bo_valence: int) -> int:
        """
        For a given atom, determines the charge based on the valence and the element that allows certain valences. 

        Args:
            atom (str): element symbol
            bo_valence (int): valence

        Returns:
            int: charge of the atom
        """

        if atom == "H":

            charge = 1 - bo_valence

        elif atom == "B":

            charge = 3 - bo_valence

        elif (atom == "P") & (bo_valence == 5):

            charge = 0

        elif (atom == "S") & (bo_valence == 6):

            charge = 0

        elif (self._atomic_valences[atom][0] != 0):

            charge = self._atomic_valence_electrons[atom] - 8 + bo_valence

        else:

            charge = 0

        return charge

    def get_total_charge(self, bo_matrix: np.ndarray) -> tuple:
        """
        Determines the total charge as well is the sum of all absolute atomic charges of the molecule based on the bond order matrix.

        Args:
            bo_matrix (np.ndarray): bond order matrix

        Returns:
            int: total charge
            int: sum of all absolute atomic charges
        """

        bo_valences = list(bo_matrix.sum(axis=1))

        charges = []

        for i, atom in enumerate(self.atoms):

            if i < self.n_unsaturated_atoms:

                q = self.get_atomic_charge(atom, bo_valences[i])

                if atom == "C":

                    n_single_bonds = list(bo_matrix[i, :]).count(1)

                    if (n_single_bonds == 2) & (bo_valences[i] == 2):

                        q = 2

                    elif (n_single_bonds == 3):

                        q = 1

                charges.append(q)

        return np.abs(sum(charges)), sum(np.abs(charges))

    def check_bo_matrix(self, bo_matrix: np.ndarray, valence: list, degree_unsaturation: list):
        """
        Checks if the bond order matrix satisfies the conditions given by 10.1002/bkcs.10334.

        Args:
            bo_matrix (np.ndarray): bond order matrix.
            valence (list): atomic valences for each atom.
            degree_unsaturation (list): degree of unsaturation for each atom.

        Returns:
            bool: if both conditions are fullfilled, returns True.
        """

        if not self.check_valence(bo_matrix, valence):

            return False

        first_condition = (
            bo_matrix-self.cn_matrix).sum() == sum(degree_unsaturation)

        #total_charge, _ = self.get_total_charge(bo_matrix)

        #second_condition = (total_charge == 0)

        #if first_condition and second_condition:

        if first_condition:

            return True

        return False

    def check_valence(self, bo_matrix: np.ndarray, valence: list):
        """
        Checks wether the bond order matrix violates the allowed valences.

        Args:
            bo_matrix (np.ndarray): bond order matrix.
            valence (list): valences for each atom.

        Returns:
            bool: if no valences are violates, returns True. 
        """

        sum_bond_orders_per_atom = list(bo_matrix.sum(axis=1))

        for atom_valence, sum_bond_orders in zip(valence, sum_bond_orders_per_atom):

            if sum_bond_orders > atom_valence:

                return False

        return True
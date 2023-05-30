import numpy as np
import itertools
import molbar.graph.bond_order as bo
import networkx as nx

atomic_number = {'H': 1, 'He': 2,
                 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
                 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
                 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
                 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54,
                 'Cs': 55, 'Ba': 56,
                 'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
                 'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86,
                 'Fr': 87, 'Ra': 88, 'Ac': 89,
                 'Th': 90, 'Pa': 91, 'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103,
                 'Rf': 104, 'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110, 'Rg': 111, 'Cn': 112, 'Nh': 113, 'Fl': 114, 'Mc': 115, 'Lv': 116, 'Ts': 117, 'Og': 118}


atomic_valences = {'H': [0], 'D': [0], 'He': [0],
                   'Li': [0], 'Be': [0], 'B': [3, 4], 'C': [4], 'N': [4,3], 'O': [2], 'F': [1], 'Ne': [0],
                   'Na': [0], 'Mg': [0], 'Al': [3, 4], 'Si': [4], 'P': [5, 3], 'S': [6, 4, 2], 'Cl': [0], 'Ar': [0],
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


class Bonds:

    def get_bo_matrix(self):
        """
        Returns bond order matrix.

        Returns:
            np.ndarray: Bond order matrix.
        """

        # Determines atomic numbers of each element as Fortran array
        atomic_numbers = np.asfortranarray(
            [atomic_number[atom] for atom in self.atoms])

        # Determines valences of each atom
        self.cn_valences = self.cn_matrix.sum(axis=1)

        # Determines all possible valence combinations of all atoms
        
        connected_unsatured_atoms = self.get_connected_unsaturated_atoms()

        bo_matrix = self.cn_matrix.copy()

        for core_atoms in connected_unsatured_atoms:

            core_atoms = list(core_atoms)

            adjacent_atoms = list(set([adjacent_atom for core_atom in core_atoms for adjacent_atom in self.graph[core_atom] if adjacent_atom not in core_atoms]))

            atomic_indices = core_atoms + adjacent_atoms

            fragment_n_atoms = len(atomic_indices)

            fragment_atoms = self.atoms[atomic_indices]

            fragment_cn_matrix = np.asfortranarray(self.cn_matrix[np.ix_(atomic_indices, atomic_indices)])

            fragment_atomic_numbers = atomic_numbers[atomic_indices]

            fragment_cn_valences = np.concatenate((self.cn_valences[core_atoms], np.array([1]*len(adjacent_atoms))))

            fragments_all_possible_valences = self.get_combinations_of_valences(fragment_atoms, fragment_cn_valences, len(core_atoms))

            #print(core_atoms,  len(core_atoms), len(adjacent_atoms))

            #print(fragments_all_possible_valences.T)
            
            
            fragments_all_possible_valences = []

            idx = 0

            for i in range(len(core_atoms)):

                if fragment_atoms[i] == "C":

                    fragments_all_possible_valences.append(4)

                elif fragment_atoms[i] == "N":

                    idx += 1

                    if idx == 2:

                        fragments_all_possible_valences.append(4)
                    else:

                        fragments_all_possible_valences.append(3)

                elif fragment_atoms[i] == "H":

                    fragments_all_possible_valences.append(1)

                print(i+1, core_atoms[i]+1, fragment_atoms[i], fragments_all_possible_valences[-1])

            fragments_all_possible_valences = np.array([fragments_all_possible_valences]).T

            fragment_bo_matrix = bo.bond_order_detection.get_best_bo_matrix(fragment_n_atoms, len(core_atoms), fragment_cn_matrix, fragment_cn_valences, fragment_atomic_numbers, fragments_all_possible_valences)

            # Updates bond order matrix
            bo_matrix[np.ix_(atomic_indices, atomic_indices)] = fragment_bo_matrix

        return bo_matrix


    def get_bond_orders(self) -> None:
        """
        Goes through final bond order matrix and collects double and triple bonds.
        """

        # Determines bond order matrix
        bo_matrix = self.get_bo_matrix()

        self.single_bonds = np.argwhere(np.triu(bo_matrix) ==  1).tolist()

        self.double_bonds = np.argwhere(np.triu(bo_matrix) == 2).tolist()

        print(np.array(self.double_bonds)+1)

        self.triple_bonds = np.argwhere(np.triu(bo_matrix) == 3).tolist()

        print(np.array(self.triple_bonds)+1)

        self.add_amide_double_bond()

        #self.refine_bonds()

    def add_amide_double_bond(self) -> None:
        """
        Adds an amine bond to the molecule if a suitable nitrogen atom is found adjacent to a double bond between a carbon and an oxygen atom.
        """
        for double_bond in self.double_bonds:
            if self.atoms[double_bond[0]] == 'C' and self.atoms[double_bond[1]] == 'O':
                for adjacent_atom in self.graph[double_bond[0]]:
                    if (self.atoms[adjacent_atom] == 'N') and (self.cn_valences[adjacent_atom] == 3):
                        first_atom, second_atom = sorted([double_bond[0], adjacent_atom])
                        bond = [first_atom, second_atom]
                        if bond not in self.double_bonds:
                            self.double_bonds.append(bond)
                        if bond in self.single_bonds:
                            self.single_bonds.remove(bond)
            elif self.atoms[double_bond[1]] == 'C' and self.atoms[double_bond[0]] == 'O':
                for adjacent_atom in self.graph[double_bond[1]]:
                    if (self.atoms[adjacent_atom] == 'N') and (self.cn_valences[adjacent_atom] == 3):
                        first_atom, second_atom = sorted([double_bond[1], adjacent_atom])
                        bond = [first_atom, second_atom]
                        if bond not in self.double_bonds:
                            self.double_bonds.append(bond)
                        if bond in self.single_bonds:
                            self.single_bonds.remove(bond)

    def refine_bonds(self):
        """
        Refines the bond orders of the molecule as long chains of CC bonds are not easy to determine for algo.
        Sets all CC bonds to double bonds if each are adjacent to only two atoms.
        """

        refined_single_bonds = self.single_bonds.copy()

        for bond in self.single_bonds:

            if (self.atoms[bond[0]] == 'C') & (self.atoms[bond[1]] == 'C'):

                if (self.cn_valences[bond[0]] == 2) & (self.cn_valences[bond[1]] == 2):

                    self.double_bonds.append(bond)

                    refined_single_bonds.remove(bond)
        
        self.single_bonds = refined_single_bonds

        refined_triple_bonds = self.triple_bonds.copy()

        for bond in self.triple_bonds:

            if (self.atoms[bond[0]] == 'C') & (self.atoms[bond[1]] == 'C'):

                if (self.cn_valences[bond[0]] == 2) & (self.cn_valences[bond[1]] == 2):

                    self.double_bonds.append(bond)

                    refined_triple_bonds.remove(bond)
        
        self.triple_bonds = refined_triple_bonds


    def get_combinations_of_valences(self, atoms: list, cn_valences: list, n_core_atoms: int) -> list:
        """
        Checks for each which valences are possible (valence must be greater than actual coordination number) and creates itertools.product
        representing all atomic valence combinations.

        Returns:
            itertools.product: all atomic valence combinations
        """
        all_possible_valences = []

        for n in range(n_core_atoms):
            atom = atoms[n]
            cn_valence = cn_valences[n]
            # For each atom, gets all possible valences
            possible_valences = atomic_valences[atom]
            if (atom == "S"):
                
                if (cn_valence <= 2):
                
                    possible_valence_for_atom = [2]
                
                elif (cn_valence == 3):

                    possible_valence_for_atom = [4]

                elif ((cn_valence == 4) | (cn_valence == 5) | (cn_valence == 6)):

                    possible_valence_for_atom = [6]

                else:
                        
                    possible_valence_for_atom = [cn_valence]

            # If atom has no valence of 0 and coordination number is less than maximum possible valence, then all select all possible valences.
            elif (0 not in atomic_valences[atom]) & (cn_valence <= max(possible_valences)):

                possible_valence_for_atom = [
                    valence for valence in atomic_valences[atom] if valence >= cn_valence]
            else:
                # If atom has valence of 0 or coordination number is greater than maximum possible valence, then only select coordination number as possible valence.
                # This refers to being only singly bonded.
                possible_valence_for_atom = [cn_valence]

            all_possible_valences.append(possible_valence_for_atom)
        
        # For each adjacent atom, aka saturated atom, only select coordination number as possible valence 
        # (we cut the graph, and its coordination number is only one while already beeing saturated)
        for cn_valence in cn_valences[n_core_atoms:]:

            all_possible_valences.append([cn_valence])

        # Creates itertools.product of all possible valences
        return np.asfortranarray([list for list in itertools.product(*all_possible_valences)]).T

    def get_connected_unsaturated_atoms(self):

        unsaturated_atoms = np.array([i for i, atom in enumerate(self.atoms) if (self.cn_valences[i] < atomic_valences[atom][0])])

        unsaturated_edges = np.array([edge for edge in np.argwhere(self.cn_matrix == 1) if all([atom in unsaturated_atoms for atom in edge])])

        nx_graph = nx.Graph()
        
        nx_graph.add_nodes_from(unsaturated_atoms)

        nx_graph.add_edges_from(unsaturated_edges)

        connected_components = nx.connected_components(nx_graph)

        return [fragment for fragment in connected_components if len(fragment) >= 2]





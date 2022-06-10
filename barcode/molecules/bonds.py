import numpy as np
from exceptions.error import UnusualValence
import sys

db_average_bond_orders = {'X': [], 'H': [], 'D': [], 'He': [],
     'Li': [], 'Be': [], 'B': [1.50], 'C': [1.33, 2.00], 'N': [1.50], 'O': [2.00], 'F': [], 'Ne': [],
     'Na': [], 'Mg': [], 'Al': [1.50], 'Si': [1.20, 1.25, 1.33, 2.0], 'P': [1.25, 1.50], 'S': [1.20, 1.50, 2.00], 'Cl': [], 'Ar': [],
     'K': [], 'Ca': [], 'Sc': [], 'Ti': [], 'V': [], 'Cr': [], 'Mn': [], 'Fe': [], 'Co': [], 'Ni': [], 'Cu': [], 'Zn': [], 'Ga': [1.50], 'Ge': [1.20, 1.25, 1.33, 2.00], 'As': [1.20, 1.25, 1.50], 'Se': [1.25, 1.50, 2.00], 'Br': [], 'Kr': [],
     'Rb': [], 'Sr': [], 'Y': [], 'Zr': [], 'Nb': [], 'Mo': [], 'Tc': [], 'Ru': [], 'Rh': [], 'Pd': [], 'Ag': [], 'Cd': [], 'In': [1.50], 'Sn': [1.20, 1.25, 1.33, 2.00], 'Sb': [1.20, 1.25, 1.50], 'Te': [1.25, 1.50, 2.00], 'I':  [], 'Xe': [],
     'Cs': [], 'Ba': [],
     'La': [], 'Ce': [], 'Pr': [], 'Nd': [], 'Pm': [], 'Sm': [], 'Eu': [], 'Gd': [], 'Tb': [], 'Dy': [], 'Ho': [], 'Er': [], 'Tm': [], 'Yb': [], 'Lu': [],
     'Hf': [], 'Ta': [], 'W': [], 'Re': [], 'Os': [], 'Ir': [], 'Pt': [], 'Au': [], 'Hg': [], 'Tl': [], 'Pb': [], 'Bi': [], 'Po': [], 'At': [], 'Rn': [],
     'Fr': [], 'Ra': [],
     'Ac': [], 'Th': [], 'Pa': [], 'U': [], 'Np': [], 'Pu': [], 'Am': [], 'Cm': [], 'Bk': [], 'Cf': [], 'Es': [], 'Fm': [], 'Md': [], 'No': [], 'Lr': [],
     'Rf': [], 'Db': [], 'Sg': [], 'Bh': [], 'Hs': [], 'Mt': [], 'Ds': [], 'Rg': [], 'Cn': [], 'Nh': [], 'Fl': [], 'Mc': [], 'Lv': [], 'Ts': [], 'Og': []}

tb_average_bond_orders = {'X': [], 'H': [], 'D': [], 'He': [],
     'Li': [], 'Be': [], 'B': [], 'C': [2.00], 'N': [3.00], 'O': [2.00], 'F': [], 'Ne': [],
     'Na': [], 'Mg': [], 'Al': [], 'Si': [], 'P': [], 'S': [], 'Cl': [], 'Ar': [],
     'K': [], 'Ca': [], 'Sc': [], 'Ti': [], 'V': [], 'Cr': [], 'Mn': [], 'Fe': [], 'Co': [], 'Ni': [], 'Cu': [], 'Zn': [], 'Ga': [], 'Ge': [], 'As': [], 'Se': [], 'Br': [], 'Kr': [],
     'Rb': [], 'Sr': [], 'Y': [], 'Zr': [], 'Nb': [], 'Mo': [], 'Tc': [], 'Ru': [], 'Rh': [], 'Pd': [], 'Ag': [], 'Cd': [], 'In': [], 'Sn': [], 'Sb': [], 'Te': [], 'I':  [], 'Xe': [],
     'Cs': [], 'Ba': [],
     'La': [], 'Ce': [], 'Pr': [], 'Nd': [], 'Pm': [], 'Sm': [], 'Eu': [], 'Gd': [], 'Tb': [], 'Dy': [], 'Ho': [], 'Er': [], 'Tm': [], 'Yb': [], 'Lu': [],
     'Hf': [], 'Ta': [], 'W': [], 'Re': [], 'Os': [], 'Ir': [], 'Pt': [], 'Au': [], 'Hg': [], 'Tl': [], 'Pb': [], 'Bi': [], 'Po': [], 'At': [], 'Rn': [],
     'Fr': [], 'Ra': [],
     'Ac': [], 'Th': [], 'Pa': [], 'U': [], 'Np': [], 'Pu': [], 'Am': [], 'Cm': [], 'Bk': [], 'Cf': [], 'Es': [], 'Fm': [], 'Md': [], 'No': [], 'Lr': [],
     'Rf': [], 'Db': [], 'Sg': [], 'Bh': [], 'Hs': [], 'Mt': [], 'Ds': [], 'Rg': [], 'Cn': [], 'Nh': [], 'Fl': [], 'Mc': [], 'Lv': [], 'Ts': [], 'Og': []}

atomic_valences = {'X': [2], 'H': [1], 'D': [1], 'He': [],
     'Li': [], 'Be': [], 'B': [3], 'C': [4], 'N': [3, 5], 'O': [2], 'F': [], 'Ne': [],
     'Na': [], 'Mg': [], 'Al': [3], 'Si': [2, 4, 5, 6], 'P': [3, 5], 'S': [2, 3, 6], 'Cl': [], 'Ar': [],
     'K': [], 'Ca': [], 'Sc': [], 'Ti': [], 'V': [], 'Cr': [], 'Mn': [], 'Fe': [], 'Co': [], 'Ni': [], 'Cu': [], 'Zn': [], 'Ga': [3], 'Ge': [2, 4, 5, 6], 'As': [3,5,6], 'Se': [2, 3, 6], 'Br': [], 'Kr': [],
     'Rb': [], 'Sr': [], 'Y': [], 'Zr': [], 'Nb': [], 'Mo': [], 'Tc': [], 'Ru': [], 'Rh': [], 'Pd': [], 'Ag': [], 'Cd': [], 'In': [3], 'Sn': [2, 4, 5, 6], 'Sb': [3,5,6], 'Te': [2, 3, 6], 'I':  [], 'Xe': [],
     'Cs': [], 'Ba': [],
     'La': [], 'Ce': [], 'Pr': [], 'Nd': [], 'Pm': [], 'Sm': [], 'Eu': [], 'Gd': [], 'Tb': [], 'Dy': [], 'Ho': [], 'Er': [], 'Tm': [], 'Yb': [], 'Lu': [],
     'Hf': [], 'Ta': [], 'W': [], 'Re': [], 'Os': [], 'Ir': [], 'Pt': [], 'Au': [], 'Hg': [], 'Tl': [], 'Pb': [], 'Bi': [], 'Po': [], 'At': [], 'Rn': [],
     'Fr': [], 'Ra': [],
     'Ac': [], 'Th': [], 'Pa': [], 'U': [], 'Np': [], 'Pu': [], 'Am': [], 'Cm': [], 'Bk': [], 'Cf': [], 'Es': [], 'Fm': [], 'Md': [], 'No': [], 'Lr': [],
     'Rf': [], 'Db': [], 'Sg': [], 'Bh': [], 'Hs': [], 'Mt': [], 'Ds': [], 'Rg': [], 'Cn': [], 'Nh': [], 'Fl': [], 'Mc': [], 'Lv': [], 'Ts': [], 'Og': []}


class Bonds:
    """
    A class to represent bonds including their bond order and the bond type.

    Args: 
        _n_atoms (int): number of atoms in the molecule
        _atoms (np.ndarray): chemical elements of the atoms in the molecule
        _graph (dict): graph representing the molecule
        summed_coordination_number (np.ndarray): summed coordination number for one atom in order of atoms
        bond_order (np.ndarray): averages bond order for one atom in order of atoms
        double_bonds (np.ndarray): np.ndarray of list containing indices of double bond atoms. 

    Methods:
        average_bond_order(): Calculates average bond order for each atom based on valence and coordination number. -> np.ndarray
        Detects double bonds in the moleculear graph based on the average bond orders. 
    """    

    def __init__(self, n_atoms, atoms, graph, summed_coordination_number) -> None:

        self._n_atoms = n_atoms

        self._atoms = atoms

        self.graph = graph

        self.summed_coordination_number = summed_coordination_number

        self.bond_order = self.average_bond_order()

        self.double_bonds = self.detect_double_bonds()

        self.triple_bonds = self.detect_triple_bonds()
    
    def average_bond_order(self) -> np.ndarray:
        """
        Calculates average bond order for each atom based on valence and coordination number.

        Returns:
            np.ndarray: list of average bond orders for each atom. 
        """        

        bo = []

        for i in range(self._n_atoms):

            summed_cn_i = self.summed_coordination_number[i]

            valencies_i = atomic_valences[self._atoms[i]]

            n = 0

            try: 

                valency_i = valencies_i[n]

            except IndexError:

                bo.append(1)

                continue
                
            while valency_i < summed_cn_i:
                
                n += 1

                try:

                    valency_i = valencies_i[n]

                except IndexError:

                    valency_i += 1

                    if valency_i == summed_cn_i:

                        print(UnusualValence(i, self._atoms[i], valency_i), file=sys.stderr)

            if summed_cn_i != 0:
                
                bo.append(round(valency_i/summed_cn_i,2))

            else:

                bo.append(0)

        return np.array(bo)

    def detect_double_bonds(self) -> np.ndarray:
        """
        Detects double bonds in the moleculear graph based on the average bond orders. 

        Returns:
            list:  list of tuple containing atomic indices that share a double bond.
        """

        double_bonds = []

        terminal_double_bonds = []

        for i, bonded_atoms in self.graph.items():

            for j in bonded_atoms:

                if j > i:

                    if (self.bond_order[i] in db_average_bond_orders[self._atoms[i]]) & (self.bond_order[j] in db_average_bond_orders[self._atoms[j]]):

                        double_bonds.append([i,j])

                        if (self.summed_coordination_number[i] == 1):

                            terminal_double_bonds.append([j,i])

                        elif (self.summed_coordination_number[j] == 1):

                            terminal_double_bonds.append([i,j])

        final_double_bonds = []

        for double_bond in double_bonds:

            valid_double_bond = True

            for terminal_double_bond in terminal_double_bonds:

                if (terminal_double_bond[0] in double_bond) & np.array(sorted(terminal_double_bond) != double_bond).all():

                    valid_double_bond = False

                    break

            if valid_double_bond:

                final_double_bonds.append(double_bond)

        return np.array(final_double_bonds)


    def detect_triple_bonds(self) -> np.ndarray:
        """
        Detects double bonds in the moleculear graph based on the average bond orders. 

        Returns:
            list:  list of tuple containing atomic indices that share a double bond.
        """

        triple_bonds = []

        for i, bonded_atoms in self.graph.items():

            for j in bonded_atoms:

                if j > i:

                    if (self.bond_order[i] in tb_average_bond_orders[self._atoms[i]]) & (self.bond_order[j] in tb_average_bond_orders[self._atoms[j]]):

                        triple_bonds.append([i,j])
    
        return np.array(triple_bonds)
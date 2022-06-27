import numpy as np
from molbar.exceptions.error import UnusualValence
import sys
import os
import subprocess
import shutil
from molbar.exceptions.error import FailedGFNCalculation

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

cc_typical_bond_orders = np.array([0, 1, 1.5, 2, 3, 4])

typical_bond_orders = np.array([0, 1, 2, 3, 4])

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

    def __init__(self,path, n_atoms, atoms, graph, summed_coordination_number, gfn_version=0) -> None:

        xtb_success = False
        
        self.file_path = path

        self._n_atoms = n_atoms

        self._atoms = atoms

        self.graph = graph

        self.summed_coordination_number = summed_coordination_number

        self.gfn = gfn_version

        xtb_success = self.xtb_bond_orders()

        if xtb_success == False:

            self.bond_order = self.average_bond_order()

            self.double_bonds = self.detect_double_bonds()

            self.triple_bonds = self.detect_triple_bonds()


    def xtb_bond_orders(self):

        tmp_dir = self.file_path.replace(".xyz",".tmp")

        cur_dir = os.getcwd()

        path_tmp_dir = os.path.join(cur_dir, tmp_dir)

        if os.path.isdir(path_tmp_dir):

            shutil.rmtree(path_tmp_dir)
 
        os.mkdir(path_tmp_dir)

        os.chdir(path_tmp_dir)
        
        proc = subprocess.Popen(["xtb", os.path.join(cur_dir, self.file_path), f"--gfn{self.gfn}", "--wbo"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        try:

            proc.communicate(timeout=60)

        except subprocess.TimeoutExpired:

            proc.kill()

            proc.communicate()

        os.chdir(cur_dir)

        if proc.returncode != 0:

            print(FailedGFNCalculation(self.file_path))

            shutil.rmtree(path_tmp_dir)

            return False

        try:

            with open(os.path.join(path_tmp_dir, "wbo"), "r") as file:

                wbo_file = file.readlines()

        except FileNotFoundError:

            return False

        pre_wbo = [[x for x in line.replace("\n","").split(" ") if x != ""] for line in wbo_file]

        double_bonds = []

        triple_bonds = []

        for bond in pre_wbo:

            if (self._atoms[int(bond[0])-1] == "C") & (self._atoms[int(bond[0])-1] == "C"):

                i = (np.abs(cc_typical_bond_orders - float(bond[2]))).argmin()

            else:

                i = (np.abs(typical_bond_orders - float(bond[2]))).argmin()

            bond_order = typical_bond_orders[i]

            if (bond_order == 1.5) | (bond_order == 2.0) :

                double_bonds.append([int(bond[0])-1,int(bond[1])-1])

            if (bond_order == 3.0):

                triple_bonds.append([int(bond[0])-1, int(bond[1])-1])

        self.double_bonds = double_bonds

        self.triple_bonds = triple_bonds

        shutil.rmtree(path_tmp_dir)

        return True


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

                        print(UnusualValence(self.file_path, i, self._atoms[i], valency_i), file=sys.stderr)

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
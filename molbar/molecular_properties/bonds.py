import numpy as np
import os
import subprocess
import shutil
import warnings
import json
from molbar.exceptions.error import MolBarGenerationError

metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
                   "Tl", "PB", "Bi", "Po", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf",
                   "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Uut", "Fl", "Lv"}

cc_typical_bond_orders = np.array([0, 1, 1.2, 2, 3, 4])

typical_bond_orders = np.array([0, 1, 2, 3, 4])

wbo_metall_threshold = {0: 0.15, 2: 0.15}

wbo_threshold = 0.75


class Bonds:
    """
    A class to represent bonds and to determine the their bond order.

    Methods:
        get_properties: Returns the important properties of the Bond class like coordination matrix and list of double bonds as well as triple bonds.
        run_gfn_xtb: Runs the GFNn-xTB calculation for bond orders
        calculate_bond_orders: Calculates WBO between ith and jth atom based GFNn-xTB methods.
        read_bond_orders: Reads the calculated bond orders from GFNn-xTB calculation and constructs wbo matrix.
        coordination_matrix: Calculates coordination matrix based on WBO matrix, if coordination between ith and jth atom, then entry equals 1, else 0.
        integer_bond_orders: Classifies WBO between atoms as single, double and triple bonds and returns a list of double or triple bonded atoms.
    """

    def __init__(self, path: str, natoms: int, atoms: np.ndarray, xtb_method: int) -> None:
        """
        Constructs the Bonds class. 

        Args:
            path (str): path to .xyz-file.
            natoms (int): number of atoms in the molecule.
            atoms (np.ndarray): chemical elements.
            xtb_method (int): GFNn-xTB to be used.
        """

        self._file_path = path

        self._cur_dir = os.getcwd()

        self._path_tmp_dir = os.path.join(
            self._cur_dir, self._file_path.replace(".xyz", ".tmp"))

        self._n_atoms = natoms

        self._atoms = atoms

        self._xtb_method = xtb_method

        self.calculate_bond_orders()

        self.wbo_matrix = self.read_bond_orders()


    def get_properties(self) -> tuple:
        """
        Returns the important properties of the Bond class like coordination matrix and list of double bonds as well as triple bonds.

        Returns:
            cn_matrix (np.ndarray): coordination matrix.
            double_bonds (list): list if atomic indices involed in double bonds.
            triple_bonds (list): list of atomic indices involved in triple bonds.
        """ 

        cn_matrix = self.coordination_matrix()

        double_bonds, triple_bonds = self.integer_bond_orders()      

        return cn_matrix, double_bonds, triple_bonds


    def run_gfn_xtb(self, method: int):
        """
        Runs the GFNn-xTB calculation for bond orders

        Args:
            method (int): either 0 or 2 for GFN0-xTB or GFN2-xTB respectively.

        Returns:
            int: subprocess.Popen.returncode (if != 0, process failed)
        """

        proc = subprocess.Popen(f"xtb {os.path.join(self._cur_dir, self._file_path)} --gfn {method} --wbo --json",
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)

        try:

            proc.communicate(timeout=60)

        except subprocess.TimeoutExpired:

            proc.kill()

            proc.communicate()

        if (proc.returncode != 0):

            warnings.warn(
                f"Warning for molecule {self._file_path}:  Failed GFN{method}-xTB calculation, trying bond order detection by GFN2-xTB instead...", RuntimeWarning)

        os.chdir(self._cur_dir)

        return proc.returncode

    def calculate_bond_orders(self):
        """
        Calculates WBO between ith and jth atom based GFNn-xTB methods.

        Returns:
            np.ndarray: WBO matrix with entries as WBO between ith and jth atom based an GFNn-xTB method.
        """

        if os.path.isdir(self._path_tmp_dir):

            shutil.rmtree(self._path_tmp_dir)

        os.mkdir(self._path_tmp_dir)

        os.chdir(self._path_tmp_dir)

        if self._xtb_method == 0:

            proc_return_code = self.run_gfn_xtb(method=0)

            if proc_return_code != 0:

                self._xtb_method = 2

        if (self._xtb_method == 2):

            proc_return_code = self.run_gfn_xtb(method=2)

            if proc_return_code != 0:

                raise MolBarGenerationError(
                    self._file_path, f"Warning for molecule {self._file_path}:  Bond orders could not calculated by any GFNn-xTB method")

    def read_bond_orders(self):
        """
        Reads the calculated bond orders from GFNn-xTB calculation and constructs wbo matrix.

        Returns:
            np.ndarray: WBO matrix with entries as WBO between ith and jth atom based an GFNn-xTB method.
        """

        try:

            with open(os.path.join(self._path_tmp_dir, "wbo"), "r") as file:

                wbo_file = file.readlines()

            with open(os.path.join(self._path_tmp_dir, "xtbout.json"), "r") as file:

                xtbout = json.load(file)

                self.energy = xtbout["total energy"]

                self.method = xtbout["method"]

        except FileNotFoundError:

            shutil.rmtree(self._path_tmp_dir)

            warnings.warn(
                f"Warning for molecule {self._file_path}:  Bond orders could not calculated by any GFNn-xTB method", RuntimeWarning)

            raise MolBarGenerationError(
                self._file_path, f"Warning for molecule {self._file_path}:  Bond orders could not calculated by any GFNn-xTB method")

        shutil.rmtree(self._path_tmp_dir)

        wbo_line = [[x for x in line.replace("\n", "").split(
            " ") if x != ""] for line in wbo_file]

        bo_matrix = np.zeros((self._n_atoms, self._n_atoms))

        for bond in wbo_line:

            a = int(bond[0])-1
            b = int(bond[1])-1
            wbo = float(bond[2])

            if ((self._atoms[a] in metall_elements) or (self._atoms[b] in metall_elements)) and (wbo > wbo_metall_threshold[self._xtb_method]):

                bo_matrix[a, b] = wbo_threshold

            else:
                bo_matrix[a, b] = wbo

        return bo_matrix

    def coordination_matrix(self):
        """
        Calculates coordination matrix based on WBO matrix, if coordination between ith and jth atom, then entry equals 1, else 0.

        Returns:
            np.ndarray: coordination matrix
        """

        cn_matrix = np.where(self.wbo_matrix >= wbo_threshold, 1, 0)

        return np.maximum(cn_matrix, cn_matrix.transpose())

    def integer_bond_orders(self):
        """
        Classifies WBO between atoms as single, double and triple bonds and returns a list of double or triple bonded atoms.

        Returns:
            np.ndarray: np.ndarray of list containing indices of double bond atoms.
            np.ndarray: np.ndarray of list containing indices of triple bond atoms.
        """

        double_bonds = []

        triple_bonds = []

        for a in range(self._n_atoms):

            for b in range(self._n_atoms):

                if b > a:

                    if (self._atoms[a] == "C") | (self._atoms[b] == "C"):

                        bo_index = (np.abs(cc_typical_bond_orders -
                                    self.wbo_matrix[a, b])).argmin()

                        bond_order = cc_typical_bond_orders[bo_index]

                    else:

                        bo_index = (np.abs(typical_bond_orders -
                                    self.wbo_matrix[a, b])).argmin()

                        bond_order = typical_bond_orders[bo_index]

                    if (bond_order == 1.2) | (bond_order == 2.0):

                        double_bonds.append([a, b])

                    if (bond_order == 3.0):

                        triple_bonds.append([a, b])

        return double_bonds, triple_bonds

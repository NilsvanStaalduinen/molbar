import numpy as np
import os
from pyscf import gto
from pyscf import scf

metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
                   "Tl", "PB","Bi","Po","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf",
                   "Db", "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Uut","Fl","Lv"}

cc_typical_bond_orders = np.array([0, 1, 1.35, 2, 3, 4])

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

    def __init__(self, path, natoms, atoms) -> None:

        self.file_path = path

        self.natoms = natoms

        self.atoms = atoms

        self.wbo_matrix = self.pyscf_bond_orders()

        self.cn_matrix = self.coordination_matrix()

        self.double_bonds, self.triple_bonds = self.integer_bond_orders()

    
    def pyscf_bond_orders(self):

        cur_dir = os.getcwd()

        mol = gto.Mole()

        mol.atom = os.path.join(cur_dir, self.file_path)

        mol.basis = 'def2-SVP'

        try:

            mol.build()

        except RuntimeError:

            mol.charge += -1

            mol.build()

        bsf_per_atom = {i: [] for i in range(mol.natm)}

        for i, bsf in zip(range(len(mol.ao_labels())), mol.ao_labels()):

            aufpunkt = int(bsf.split(" ")[0])

            bsf_per_atom[aufpunkt].append(i)

        rhf = scf.RHF(mol)

        D = rhf.init_guess_by_minao()

        S = rhf.get_ovlp()

        DS = np.matmul(D, S)

        bonds = []

        for a in range(self.natoms):

            for b in range(self.natoms):

                if b > a:

                    wbo = 0.0
                    for mu in bsf_per_atom[a]:
                        for nu in bsf_per_atom[b]:

                            wbo += DS[mu,nu]*DS[nu,mu]

                    if (mol.atom_symbol(a) in metall_elements) or (mol.atom_symbol(b) in metall_elements):

                        if wbo > 0.15: 

                            wbo = 0.5

                    bonds.append(wbo)

                else:

                    bonds.append(0.0)

        bo_matrix = np.array(np.reshape(bonds, (self.natoms, -1)))
            
        return bo_matrix
    
    def coordination_matrix(self):

        cn_matrix = np.where(self.wbo_matrix >= 0.5, 1, 0)

        return np.maximum( cn_matrix, cn_matrix.transpose() )

    
    def integer_bond_orders(self):

        double_bonds = []

        triple_bonds = []
        
        for a in range(self.natoms):
            for b in range(self.natoms):

                if b > a:

                    if (self.atoms[a] == "C") & (self.atoms[b] == "C"):

                        bo_index = (np.abs(cc_typical_bond_orders - self.wbo_matrix[a,b])).argmin()

                        bond_order = cc_typical_bond_orders[bo_index]

                    else:

                        bo_index = (np.abs(typical_bond_orders - self.wbo_matrix[a,b])).argmin()
                
                        bond_order = typical_bond_orders[bo_index]

                    if (bond_order == 1.35) | (bond_order == 2.0) :

                        double_bonds.append([a,b])

                    if (bond_order == 3.0):

                        triple_bonds.append([a,b])

        return double_bonds, triple_bonds


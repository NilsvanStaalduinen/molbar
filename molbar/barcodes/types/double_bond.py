from molbar.molecules.molecule import Molecule
import numpy as np
from molbar.coordinates.vector import Vector
from scipy.stats import rankdata

# Nuclear charge Z for each element
Z = {'X': 0, 'H': 1, 'D': 1, 'He': 2,
     'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
     'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
     'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
     'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I':  53, 'Xe': 54,
     'Cs': 55, 'Ba': 56,
     'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
     'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86,
     'Fr': 87, 'Ra': 88,
     'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103,
     'Rf': 104, 'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110, 'Rg': 110, 'Cn': 111, 'Nh': 112, 'Fl': 113, 'Mc': 114, 'Lv': 115, 'Ts': 116, 'Og': 117}

metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
                   "Tl", "PB","Bi","Po","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf",
                   "Db", "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Uut","Fl","Lv"}
 
class Double_Bond:


    def __init__(self, isomer: Molecule, verbose) -> None:

        self._isomer = isomer

        self.verbose = verbose

        if self.verbose:

            self.debug = {}
        
        chirality_indices = []

        for double_bond in self._isomer.double_bonds:

            if (self._isomer.atom_in_ring(double_bond[0]) == False) | (self._isomer.atom_in_ring(double_bond[1]) == False) :
                
                G = self.cis_trans_isomer(double_bond)

                if G != 0:

                    chirality_indices.append([double_bond, G])

        self.chirality_indices = chirality_indices

   
    def cis_trans_isomer(self, bond: np.ndarray) -> int:

        i = bond[0]

        j = bond[1]

        if (self._isomer.geometry_classes[i] != "linear_cn1") and (self._isomer.geometry_classes[j] != "linear_cn1") and (self._isomer.geometry_classes[i] != "linear_cn2") and (self._isomer.geometry_classes[j] != "linear_cn2"):

            ith_adjacent_atoms = self._isomer.graph[i].copy()

            ith_adjacent_atoms.remove(j)

            if (self._isomer.atoms[i] == "C") & (np.in1d(self._isomer.atoms[ith_adjacent_atoms], ["N", "O", "F"]).all()):

                return 0

            if len(ith_adjacent_atoms) > 0:

                ith_pre_rank = self._isomer.priorities[ith_adjacent_atoms]

                ith_rank = rankdata(ith_pre_rank, method="min", axis=0)

        
            else:

                return 0

            jth_adjacent_atoms = self._isomer.graph[j].copy()

            jth_adjacent_atoms.remove(i)

            if (self._isomer.atoms[j] == "C") & (np.in1d(self._isomer.atoms[jth_adjacent_atoms], ["N", "O", "F"]).all()):

                return 0

            if len(jth_adjacent_atoms) > 0:

                jth_pre_rank = self._isomer.priorities[jth_adjacent_atoms]

                jth_rank = rankdata(jth_pre_rank, method="min", axis=0)

            else:

                return 0

            if (len(ith_rank) != len(set(ith_rank))) | (len(jth_rank) != len(set(jth_rank))):

                return 0

            ith_substituent = ith_adjacent_atoms[np.argmax(ith_rank)]
        
            if (self._isomer.atoms[ith_substituent] not in metall_elements) & (len(ith_adjacent_atoms) > 1):

                ith_substituent = ith_adjacent_atoms[np.argmin(ith_rank)]

            else:

                index = 0

                return index

            jth_substituent = jth_adjacent_atoms[np.argmax(jth_rank)]

            if (self._isomer.atoms[jth_substituent] not in metall_elements) & (len(jth_adjacent_atoms) > 1):

                jth_substituent = jth_adjacent_atoms[np.argmin(jth_rank)]

            else:

                index = 0

                return index

            dihedral_angle = np.abs(Vector(self._isomer.geometry[ith_substituent], self._isomer.geometry[i], self._isomer.geometry[j], self._isomer.geometry[jth_substituent]).calculate_dihedral())

            if dihedral_angle < 45:

                index = 1

            elif (dihedral_angle > 135) and (dihedral_angle < 225):

                index = -1

            else:

                index = 0

            if self.verbose:

                self.debug[",".join([str(atom+1) for atom in bond])] = {"first_substituent": str(ith_substituent+1), "second_substituent": str(jth_substituent+1), "dihedral_angle": str(dihedral_angle), "index": str(index)}

            return index

        else:
            return 0
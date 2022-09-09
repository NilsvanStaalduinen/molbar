
from molecules.molecule import Molecule
import numpy as np
from molecules.local_molecule import Local_Molecule
from exceptions.error import AtomNotAdjacent
from scipy.stats import rankdata
import sys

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
 
class Ring:

    def __init__(self, isomer: Molecule, ring: list, verbose = False) -> None:
        
        self._isomer = isomer

        self.verbose = verbose
        
        if self.verbose:

            self.debug = {}
        
        chirality_indices = []

        for ring_atom, G in zip(ring, self.cis_trans_isomer(ring)):

            if G != 0:

                chirality_indices.append([ring_atom, int(G)])
                    
        self.chirality_indices = chirality_indices


    def determine_relative_configuration(self, i, ring):

        ith_adjacent_atoms = [atom for atom in self._isomer.graph[i] if (self._isomer.atom_in_specific_ring(atom, ring) == False) & (self._isomer.atoms[atom] not in metall_elements)]

        if len(ith_adjacent_atoms) != 2:
            
            return 0

        ith_pre_rank = self._isomer.priorities[ith_adjacent_atoms]

        ith_rank = rankdata(ith_pre_rank, method="min", axis=0)

        higher_ith_substituent = ith_adjacent_atoms[np.argmax(ith_rank)]

        ith_idx = ring.index(i)

        ith_minus_1 = ring[ith_idx-1]

        if  (ith_idx+1) < len(ring):

            ith_plus_1 = ring[ith_idx+1]

        else:

            ith_plus_1 = ring[0]

        ith_local_geometry = self._isomer.geometry[[i,ith_minus_1, higher_ith_substituent,ith_plus_1]]
            
        ith_local_atoms = self._isomer.atoms[[i,ith_minus_1, higher_ith_substituent,ith_plus_1]]

        if ith_minus_1 not in self._isomer.graph[i]:
            
            print(AtomNotAdjacent( i, ith_minus_1, ring), file=sys.stderr)

        if (len(ith_rank) == len(set(ith_rank))):

            index =  Local_Molecule(4, ith_local_atoms, ith_local_geometry, "trigonal_pyramidal", [1,3,2], kind="ring").index

            if self.verbose:

                self.debug[str(i+1)] = { "back, highest, forward": str(ith_minus_1+1) + " , " + str(higher_ith_substituent+1) + " , " +str(ith_plus_1+1), "index": str(index)}
    
            return index 

        else:

            return 0


    def cis_trans_isomer(self, ring: np.ndarray) -> int:

        G = np.array([self.determine_relative_configuration(i, ring) for i in ring])

        if len(np.where(G == 1)[0]) + len(np.where(G == -1)[0]) == 1:

            return [0]

        if len(np.where(G == 1)[0]) > len(np.where(G == -1)[0]):

            return G

        elif len(np.where(G == 1)[0]) < len(np.where(G == -1)[0]):

            return -G

        elif len(np.where(G == 1)[0]) == len(np.where(G == -1)[0]):

            pre_rank = self._isomer.priorities[ring]

            priorities = rankdata(pre_rank, method="min", axis=0)

            values = np.unique(priorities)

            for _ in range(len(values)):

                argmax = np.argmax(values)

                idx_with_same_max_value = np.where(priorities == values[argmax])

                if np.all(G[idx_with_same_max_value] == 1):

                    return G

                elif np.all(G[idx_with_same_max_value] == -1):

                    return -G

                else:
                    values[argmax] = -1
        
            return G

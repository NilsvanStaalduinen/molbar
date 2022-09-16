from molbar.molecules.molecule import Molecule
from molbar.molecules.local_molecule import Local_Molecule
from scipy.stats import rankdata
import numpy as np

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
 
class Stereocenter:

    def __init__(self, isomer: Molecule, verbose=False) -> None:

        self.verbose = verbose

        if self.verbose:

            self.debug = {}

        self._isomer = isomer
        
        chirality_indices = []

        for i in range(self._isomer.n_atoms):

            G = self.stereocentral_chirality(i)

            if G != 0:

                chirality_indices.append([i, G])

        self.chirality_indices = chirality_indices

    def stereocentral_chirality(self, i: int) -> int:

        adjacent_atoms = [atom for atom in self._isomer.graph[i] if self._isomer.atoms[atom] not in metall_elements]

        if self._isomer.geometry_classes[i] not in ["tetrahedral", "trigonal_pyramidal", "epoxide"]:

            return 0

        if i not in self._isomer.metall_indices:

            pre_rank = self._isomer.priorities[adjacent_atoms]

        else:

            metall_atom = self._isomer.metall_indices.index(i)

            pre_rank = self._isomer.metall_ranks[metall_atom]

        rank = rankdata(pre_rank, method="min", axis=0)

        if len(rank) != len(set(rank)):

            return 0

        if (self._isomer.all_atoms_in_same_ring(np.concatenate((adjacent_atoms, [i]))) & (len(adjacent_atoms) == 3)) | ((Z[self._isomer.atoms[i]] <= 10) & (len(adjacent_atoms) == 4)) | (Z[self._isomer.atoms[i]] > 10):
            
            if i not in self._isomer.metall_indices:

                adjacent_atoms = [atom for atom in self._isomer.graph[i] if self._isomer.atoms[atom] not in metall_elements]

                local_atomic_idx = np.append([i], adjacent_atoms)

                local_geometry = self._isomer.geometry[local_atomic_idx]

                local_atoms = self._isomer.atoms[local_atomic_idx]

                local_natoms = len(local_geometry)

            else:

                local_geometry = self._isomer.metall_geometries[metall_atom]

                local_natoms = len(local_geometry)

                local_atoms = self._isomer.complex_elements[metall_atom]

            chirality_index = Local_Molecule(local_natoms, local_atoms, local_geometry, self._isomer.geometry_classes[i], rank, kind="stereocenter").index

            if self.verbose:

                self.debug[i+1] = {"adjacent_atoms": ",".join([str(atom+1) for atom in adjacent_atoms]), "rank": ",".join([str(atom) for atom in rank]), "chirality_index": chirality_index }

            return chirality_index

        else:

            return 0




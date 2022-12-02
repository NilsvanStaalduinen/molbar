import numpy as np
from molbar.io.xyzfile import XYZ
from molbar.molecular_properties.bonds import Bonds
from molbar.molecular_properties.graph import MolecularGraph
from molbar.molecular_properties.mass_spheres import MassSpheres
from molbar.fragmentation.fragmentate import Fragmentation
from molbar.fragmentation.indices import Fragment
from molbar.idealization.vsepr import VSEPR
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography


metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
                   "Tl", "PB", "Bi", "Po", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf",
                   "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Uut", "Fl", "Lv"}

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

atomic_masses = {'X': 0, 'H': 1.008, 'D': 1.008, 'He': 4.003,
                 'Li': 6.941, 'Be': 9.012, 'B': 10.811, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'F': 18.998, 'Ne': 20.180,
                 'Na': 22.990, 'Mg': 24.305, 'Al': 26.982, 'Si': 28.086, 'P': 30.974, 'S': 32.066, 'Cl': 35.453, 'Ar': 39.948,
                 'K': 39.098, 'Ca': 40.078, 'Sc': 44.956, 'Ti': 47.867, 'V': 50.942, 'Cr': 51.996, 'Mn': 54.938, 'Fe': 55.845, 'Co': 58.933, 'Ni': 58.693, 'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.631, 'As': 74.922, 'Se': 78.971, 'Br': 79.904, 'Kr': 84.798,
                 'Rb': 84.468, 'Sr': 87.62, 'Y': 88.906, 'Zr': 91.224, 'Nb': 92.906, 'Mo': 95.95, 'Tc': 98.907, 'Ru': 101.07, 'Rh': 102.906, 'Pd': 106.42, 'Ag': 107.868, 'Cd': 112.414, 'In': 114.818, 'Sn': 118.711, 'Sb': 121.760, 'Te': 126.7, 'I': 126.904, 'Xe': 131.294,
                 'Cs': 132.905, 'Ba': 137.328,
                 'La': 138.905, 'Ce': 140.116, 'Pr': 140.908, 'Nd': 144.243, 'Pm': 144.913, 'Sm': 150.36, 'Eu': 151.964, 'Gd': 157.25, 'Tb': 158.925, 'Dy': 162.500, 'Ho': 164.930, 'Er': 167.259, 'Tm': 168.934, 'Yb': 173.055, 'Lu': 174.967,
                 'Hf': 178.49, 'Ta': 180.948, 'W': 183.84, 'Re': 186.207, 'Os': 190.23, 'Ir': 192.217, 'Pt': 195.085, 'Au': 196.967, 'Hg': 200.592, 'Tl': 204.383, 'Pb': 207.2, 'Bi': 208.980, 'Po': 208.982, 'At': 209.987, 'Rn': 222.081,
                 'Fr': 223.020, 'Ra': 226.025,
                 'Ac': 227.028, 'Th': 232.038, 'Pa': 231.036, 'U': 238.029}

class Molecule:


    def __init__(self, path_to_file: str, gfn_version: int, verbose=False) -> None:

        """
        Constructs the Molecule class that contains information about a molecule. MolBar is calculated using the get_molbar method. 

        Args:
            path_to_file (str): path to file.
            gfn_version (int): GFNn-xTB to calculate bond orders with.
            verbose (bool): if debug file is to be generated. Defaults to False.
        """

        self.path_to_file = path_to_file

        n_atoms, geometry, atoms = XYZ(path_to_file).read_file()

        self.metall_indices = [i for i in range(
            n_atoms) if atoms[i] in metall_elements]

        cn_matrix, self.double_bonds, self.triple_bonds= Bonds(
            n_atoms, geometry, atoms, self.metall_indices).get_properties()

        """

        self.n_atoms, self.geometry, self.atoms, self.graph, self.cn_matrix, self.topology_matrix, self.distances, self.rings = MolecularGraph(
            n_atoms, geometry, atoms, self.double_bonds, self.triple_bonds, cn_matrix,  self.metall_indices).get_properties()

        self.atomic_charges = np.array([Z[element]
                                for element in self.atoms if element != "X"])

        self.geometry_classes = VSEPR(n_atoms, geometry, cn_matrix).geometry_classes

        self.priorities = MassSpheres(
            atoms, n_atoms, cn_matrix, self.distances, self.double_bonds, self.triple_bonds).get_ranking()

        self.fragments, self.fragment_distance_matrix = Fragmentation(n_atoms, self.graph, self.double_bonds, self.triple_bonds,
                                self.rings, self.distances, cn_matrix, self.priorities, self.geometry_classes).return_fragments()
        """
    def get_debug_file(self):

        graph4molden = {str(key+1): [str(value+1) for value in values] for key, values in self.graph.items()}

        db4molden = [[str(atom+1) for atom in db] for db in self.double_bonds]

        tb4molden = [[str(atom+1) for atom in tb] for tb in self.triple_bonds]

        rings4molden = [[str(atom+1) for atom in ring] for ring in self.rings]

        debug_info = {"graph": graph4molden, "double_bonds": db4molden, "triple_bonds": tb4molden, "rings": rings4molden}

        for idx, fragment in enumerate(self.fragments):

            fragment4molden = {}

            fragment4molden["all_atoms"] = [str(atom+1) for atom in fragment["all_atoms"]]

            fragment4molden["atom_priorities"] = [str(p) for p in fragment["atom_priorities"]]

            fragment4molden["core_atoms"] = [str(atom+1) for atom in fragment["core_atoms"]]

            fragment4molden["adjacent_atoms"] = [str(atom+1) for atom in fragment["adjacent_atoms"]]

            fragment4molden["core_atoms"] = [str(atom+1) for atom in fragment["core_atoms"]]

            fragment4molden["fragment_priority"] = str(fragment["fragment_priority"])

            fragment4molden["core_atoms_for_adjacent_atoms"] = {str(key+1): str(value+1) for key, value in fragment["core_atoms_for_adjacent_atoms"].items()}

            fragment4molden["all_fixed_atoms"] = [str(atom+1) for atom in fragment["adjacent_atoms"]]

            fragment4molden["bonds"] = [[str(bond[0]+1),str(bond[1]+1) ] for bond in fragment["bonds"]]

            fragment4molden["type"] = fragment["type"]

            fragment4molden["constraints"] = [[[str(atom+1) for atom in constraint[0]], constraint[1]] for constraint in fragment["constraints"]]

            debug_info[f"fragment_{idx}"] = fragment4molden
        
        return debug_info

    def get_topography_indices(self):

        enantiomeric_indices = []

        diastereomeric_indices = []

        fragment_priorities = []

        for idx, fragment in enumerate(self.fragments):

            MolFragment = Fragment(fragment, self.geometry, self.atoms,
                                self.geometry_classes, idx, self.path_to_file)

            enantiomeric_indices.append(MolFragment.enantiomeric_index)

            diastereomeric_indices.append(MolFragment.diastereomeric_index)

            fragment_priorities.append(fragment["fragment_priority"])

        fragment_priorities = np.array(fragment_priorities)

        return enantiomeric_indices, diastereomeric_indices, fragment_priorities

        
    def get_topology_barcode(self):

        self.topology_spectrum = Topology(self.n_atoms, self.topology_matrix, self.atomic_charges).spectrum

        return " ".join([str(eps) for eps in self.topology_spectrum])

    def get_non_hydrogen_topology_barcode(self):

        atoms_non_H = np.argwhere(self.atoms != "H").flatten()

        n_atoms_non_H = len(atoms_non_H)

        atomic_charges_non_H = self.atomic_charges[atoms_non_H]

        topology_matrix_non_H = self.topology_matrix[np.ix_(atoms_non_H, atoms_non_H)]

        self.topology_spectrum_non_H = Topology(n_atoms_non_H, topology_matrix_non_H ,atomic_charges_non_H ).spectrum

        return " ".join([str(eps) for eps in self.topology_spectrum_non_H])

    def get_enantiomeric_barcode(self):

        self.enantiomeric_spectrum = Topography(
            self.enantiomeric_indices, self.fragment_priorities, self.fragment_distance_matrix).spectrum
        
        return " ".join([str(eps) for eps in self.enantiomeric_spectrum])

    def get_diastereomeric_barcode(self):

        self.diastereomeric_spectrum = Topography(
            self.diastereomeric_indices, self.fragment_priorities, self.fragment_distance_matrix).spectrum

        return " ".join([str(eps) for eps in self.diastereomeric_spectrum])

    def get_molbar(self):

        self.enantiomeric_indices, self.diastereomeric_indices, self.fragment_priorities = self.get_topography_indices()

        self.topology_barcode = self.get_topology_barcode()

        self.topology_barcode_non_hydrogen = self.get_non_hydrogen_topology_barcode()

        self.enantiomeric_barcode = self.get_enantiomeric_barcode()

        self.diastereomeric_barcode = self.get_diastereomeric_barcode()

        molbar = "MolBar | 0.0.2 | " + self.topology_barcode + " | " + self.topology_barcode_non_hydrogen + \
        " | " + self.enantiomeric_barcode + " | " + self.diastereomeric_barcode

        return molbar

    def get_debug(self):

        debug_file = self.get_debug_file()

        return debug_file



    
    

    

    

    


    

    

    

    

    
    

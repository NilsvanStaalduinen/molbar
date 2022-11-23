import numpy as np
from molbar2.io.xyzfile import XYZ
from molbar2.molecular_properties.bonds import Bonds
from molbar2.molecular_properties.graph import MolecularGraph
from molbar2.molecular_properties.mass_spheres import MassSpheres
from molbar2.fragmentation.fragmentate import Fragmentation
from molbar2.fragmentation.indices import Fragment
from molbar2.idealization.vsepr import VSEPR
from molbar2.barcodes.topology import Topology
from molbar2.barcodes.topography import Topography
import sys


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

def calc_molbar(path_to_file="coord.xyz", pre_geometry=None, pre_atoms=None, gfn_version=0, verbose=False, parallel=False) -> None:
        """
        Calculates Molbar. 

        Args:
            path (str): path to file.
            geometry (np.ndarray): cartesian coordinates of the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            gfn_version (int): GFNn-xTB to calculate bond orders with. 

        Returns:
            str: MolBar
            dict: information for debugging
        """

        if (isinstance(pre_geometry, np.ndarray) == False) and (isinstance(pre_atoms, np.ndarray) == False):

            pre_n_atoms, pre_geometry, pre_atoms = XYZ(path_to_file).read_file()

        else:
            pre_n_atoms = len(pre_atoms)

        metall_indices = [i for i in range(
            pre_n_atoms) if pre_atoms[i] in metall_elements]

        Bonds_in_Molecule = Bonds(
            path_to_file, pre_n_atoms, pre_atoms, gfn_version)

        pre_cn_matrix = Bonds_in_Molecule.coordination_matrix()

        double_bonds, triple_bonds = Bonds_in_Molecule.integer_bond_orders()

        del Bonds_in_Molecule

        n_atoms, geometry, atoms, graph, cn_matrix, topology_matrix, distances, rings = MolecularGraph(
            pre_n_atoms, pre_geometry, pre_atoms, double_bonds, triple_bonds, pre_cn_matrix,  metall_indices).get_properties()

        atoms_non_H = np.argwhere(atoms != "H").flatten()

        n_atoms_non_H = len(atoms_non_H)

        atomic_charges = np.array([Z[element] for element in atoms if element != "X"])

        geometry_classes = VSEPR(n_atoms, geometry, cn_matrix).geometry_classes

        priorities = MassSpheres(
            atoms, n_atoms, cn_matrix, distances, double_bonds, triple_bonds).get_ranking()

        Fragments = Fragmentation(n_atoms, graph, double_bonds, triple_bonds, rings, distances, cn_matrix, priorities, geometry_classes)

        fragments = Fragments.return_fragments()

        fragment_distance_matrix = Fragments.fragment_distance_matrix
        
        enantiomeric_indices = []

        diastereomeric_indices = []

        fragment_priorities = []
        
        for idx, fragment in enumerate(fragments):
            
            MolFragment = Fragment(fragment, geometry, atoms, geometry_classes, idx, path_to_file)

            enantiomeric_indices.append(MolFragment.enantiomeric_index)

            diastereomeric_indices.append(MolFragment.diastereomeric_index)

            fragment_priorities.append(fragment["fragment_priority"])
        
        fragment_priorities = np.array(fragment_priorities)

        topology_barcode = Topology(n_atoms, topology_matrix, atomic_charges).barcode

        enantiomeric_barcode = Topography(enantiomeric_indices, fragment_priorities, fragment_distance_matrix).barcode

        diastereomeric_barcode = Topography(diastereomeric_indices, fragment_priorities, fragment_distance_matrix).barcode

        topology_barcode_non_H = Topology(n_atoms_non_H, topology_matrix[np.ix_(atoms_non_H, atoms_non_H)], atomic_charges[atoms_non_H]).barcode

        return "MolBar | 0.0.2 | " + topology_barcode + " | " + topology_barcode_non_H + " | " + enantiomeric_barcode + " | " + diastereomeric_barcode, {}
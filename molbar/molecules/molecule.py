import os
from threading import local
import numpy as np
import json
from ase import Atoms
from dscribe.descriptors import SOAP
from molbar.coordinates.vector import Vector
from molbar.coordinates.xyz import Geometry_in_XYZ
from molbar.molecules.molecular_graph import MolecularGraph
from molbar.molecules.bonds import Bonds
from molbar.barcodes.prioritisation.mass_spheres import MassSpheres
from molbar.molecules.complex import Complex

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

    """
    A class to represent a molecule containing all important molecular attributes like geometry, 
    atoms or its represenation as a graph, for example.

    Args:
            file_path (str): path to file containing cartesian coordinates (.xyz file type)
            geometry (np.ndarray): cartesian coordinates of the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            n_atoms (int): number of atoms in the molecule
            masses (np.ndarray): atomic masses in order of atoms
            atomic_charges (np.ndarray): atomic charges in order of atoms
            cn_matrix (np.ndarray): adjacency matrix representing bonded atoms, cn_matrix_ij == 1 , if bond between i and j, else 0
            summed_coordination_number (np.ndarray): summed coordination number for each atom in order of atoms
            graph (dict): graph representing the molecule
            rings (list): list of list, representing a ring and the atoms in that ring with their indices.
            distances (np.ndarray): distance matrix representing the graph distance between two atoms, distance_matrix_ij == n , if graph distance between i and j is equal to n.
            double_bonds (np.ndarray): list of lists containing atomic indices that form a double bond.
            triple_bonds (np.ndarray): list of lists containing atomic indices that form a triple bond.
            geometry_classes (list): list containing the local ideal geometry class of each atom in order of atoms. Determined via SOAP kernel.  
            priorities (list): atomic priorities for each atom. 

    Methods:
            atom_in_ring(i: int): Checks if ith atom is part of a molecular ring. -> bool
            atom_in_specific_ring(atom: int, ring: list): Checks if atom is part a specific ring. -> bool
            detect_geometry(atom: int): Identifies the most resembling ideal local geometry class for one atom. -> str (geometry_class)

    """

    def __init__(self, path: str, geometry: np.ndarray, atoms: np.ndarray, n_atoms: int, gfn_version=0, verbose=False) -> None:
        """
        Constructs all the necassary attributes for the molecule object. 

        Args:
            geometry (np.ndarray): cartesian coordinates of the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            n_atoms (int): number of atoms in the molecule
            Detect_Rings_and_Double_Bonds (bool, optional): If true, ring and double bonds in molecule are automatically detected. Defaults to False.
        """

        self.file_path = path

        self.geometry = geometry

        self.atoms = atoms

        self.n_atoms = n_atoms

        self.masses = np.array([atomic_masses[atom] for atom in atoms])

        self.atomic_charges = np.array([Z[element] for element in self.atoms])

        Bonding = Bonds(self.file_path, self.n_atoms, self.atoms, gfn_version)

        self.cn_matrix = Bonding.cn_matrix

        self.summed_coordination_number = np.sum(self.cn_matrix, axis=1)

        self.MolGraph = MolecularGraph(self.cn_matrix, self.atoms)

        self.graph = self.MolGraph.graph

        self.rings = self.MolGraph.detect_rings()

        self.distances = self.MolGraph.distance_matrix

        self.double_bonds = Bonding.double_bonds

        self.triple_bonds = Bonding.triple_bonds

        self.priorities = MassSpheres(
            atoms, n_atoms, self.cn_matrix, self.distances, self.double_bonds, self.triple_bonds).rank

        self.metall_indices, self.metall_geometries, self.metall_ranks, self.complex_elements = self.merge_complex_ligands()

        self.geometry_classes = [self.detect_geometry(
            i) for i in range(self.n_atoms)]

        if verbose:

            debug_double_bonds = {
                i+1: ",".join([str(atom+1) for atom in self.double_bonds[i]]) for i in range(len(self.double_bonds))}

            debug_triple_bonds = {
                i+1: ",".join([str(atom+1) for atom in self.triple_bonds[i]]) for i in range(len(self.triple_bonds))}

            debug_rings = {i+1: ",".join([str(atom+1) for atom in self.rings[i]])
                           for i in range(len(self.rings))}

            debug_graph = {
                i+1: ",".join([str(atom+1) for atom in self.graph[i]]) for i in range(self.n_atoms)}

            debug_geometry_class = {
                i+1: self.geometry_classes[i] for i in range(self.n_atoms)}

            self.debug = {"WBO_calculation_method": Bonding.method, "total_energy": Bonding.energy, "graph": debug_graph, "geometry_class": debug_geometry_class, "double_bonds": debug_double_bonds,
                          "triple_bonds": debug_triple_bonds, "rings": debug_rings}

    def merge_complex_ligands(self) -> tuple:

        metall_indices = []

        metall_geometries = []

        metall_priorities = []

        complex_elements = []

        for i in range(self.n_atoms):

            if self.atoms[i] in metall_elements:

                ligand_atoms = self.graph[i]

                complex_natoms = len(ligand_atoms) + 1

                complex_graph = np.concatenate(([i], ligand_atoms))

                complex_geometry = self.geometry[complex_graph]

                complex_atoms = self.atoms[complex_graph]

                complex_prioritiy = self.priorities[complex_graph]

                Metall_Complex = Complex(
                    i, complex_natoms, complex_atoms, complex_geometry, complex_prioritiy, self.MolGraph)

                metall_indices.append(i)

                metall_geometries.append(Metall_Complex.merged_geometry)

                metall_priorities.append(Metall_Complex.merged_rank)

                complex_elements.append(Metall_Complex.merged_elements)

        return metall_indices, metall_geometries, metall_priorities, complex_elements

    def atom_in_ring(self,  atom: int) -> bool:
        """
        Checks if ith atom is part of a molecular ring

        Args:
            atom (int): atomic index.

        Returns:
            bool: if atom part of a ring, returns True else False, bool
        """

        for ring in self.rings:

            if atom in ring:

                return True

        return False

    def atom_in_specific_ring(self, atom: int, ring: list) -> bool:
        """
        Checks if atom is part of a specific ring system.

        Args:
            atom (int): atomic index 
            ring (list): list of atomic indices forming a ring

        Returns:
            bool:  if atom part of this specific ring, returns True else False, bool

        """

        if atom in ring:

            return True

        else:

            return False

    def all_atoms_in_same_ring(self, atoms):

        for ring in self.rings:

            if np.array([self.atom_in_specific_ring(atom, ring) for atom in atoms]).all() == True:

                return True

        return False

    def detect_geometry(self, atom:int) -> str:
        """
         Identifies the most resembling ideal local geometry class for one atom.

        Returns:
            str: most resembling ideal local geometry class
        """

        neighbours = [neighbour for neighbour in self.graph[atom] if self.atoms[neighbour] not in metall_elements]

        if len(neighbours) != 0:

            if atom not in self.metall_indices:

                local_atomic_indices = np.concatenate(([atom], neighbours))

                local_geometry = self.geometry[local_atomic_indices]

                local_n_atoms = len(local_geometry)

            else:

                metall_atom = self.metall_indices.index(atom)

                local_geometry = self.metall_geometries[metall_atom]

                local_n_atoms = len(local_geometry)

            element_dummies = ["H"] * local_n_atoms

            element_dummies[0] = "C"

            soap_desc = SOAP(species=["C", "H"], rcut=2,
                             nmax=5, lmax=4, crossover=False)

            with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'soap_ideal_geometry.json')) as json_file:

                ideal_soap = json.load(json_file)

            rescaled_geometry = Geometry_in_XYZ(
                local_geometry, element_dummies).rescale_bonds()

            molecule = Atoms("".join(element_dummies), rescaled_geometry)

            soap = soap_desc.create(molecule, positions=[0])[0]

            comparison_to_soaps = {key: Vector([soap, ideal_soap[key]["soap"]]).calculate_distance(
            ) for key in ideal_soap if int(len(ideal_soap[key]["geometry"])/3) == local_n_atoms}

            if len(comparison_to_soaps) > 0:

                best_fit = min(comparison_to_soaps,
                               key=comparison_to_soaps.get)

                return best_fit.replace(".xyz", "")

            else:
                return "None"

        else:
            return "dot"
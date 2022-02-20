import os
import numpy as np
import json
from ase import Atoms
from dscribe.descriptors import SOAP
from molecules.coordination_numbers import Coordination
from geometrical_object.vector import Vector
from geometrical_object.xyz import Geometry_in_XYZ
from geometrical_object.zmatrix import Geometry_in_ZMatrix
from molecules.molecular_graph import MolecularGraph
import timeit
import networkx as nx

atomic_charges_in_pse = {

        "X": 0, "H": 1, "D": 1, "He": 2, 
        "Li": 3,"Be": 4,"B": 5,"C": 6,"N": 7,"O": 8,"F": 9,"Ne": 10,
        "Na": 11,"Mg": 12, "Al": 13, "Si": 14,"P": 15,"S": 16,"Cl": 17,"Ar": 18, 
        "K": 19, "Ca": 20, "Br": 35 ,"I":53
        
        }

atomic_valences = {

        "X": [2],"H": [1], "D": [1], "He": [0], 
        "Li": [1],"Be": [2],"B": [3],"C": [4],"N": [3],"O": [2],"F": [1],"Ne": [0],
        "Na": [1],"Mg": [2], "Al": [3], "Si": [4],"P": [3,5],"S": [2,4,6],"Cl": [1],"Ar": [0], 
        "K": [1], "Ca": [2], "Br": [1] , "I": [1]
        
        }


atomic_masses = {'X': 0, 'H' : 1.008, 'D' : 1.008,'He' : 4.003, 'Li' : 6.941, 'Be' : 9.012,\
                 'B' : 10.811, 'C' : 12.011, 'N' : 14.007, 'O' : 15.999,\
                 'F' : 18.998, 'Ne' : 20.180, 'Na' : 22.990, 'Mg' : 24.305,\
                 'Al' : 26.982, 'Si' : 28.086, 'P' : 30.974, 'S' : 32.066,\
                 'Cl' : 35.453, 'Ar' : 39.948, 'K' : 39.098, 'Ca' : 40.078,\
                 'Sc' : 44.956, 'Ti' : 47.867, 'V' : 50.942, 'Cr' : 51.996,\
                 'Mn' : 54.938, 'Fe' : 55.845, 'Co' : 58.933, 'Ni' : 58.693,\
                 'Cu' : 63.546, 'Zn' : 65.38, 'Ga' : 69.723, 'Ge' : 72.631,\
                 'As' : 74.922, 'Se' : 78.971, 'Br' : 79.904, 'Kr' : 84.798,\
                 'Rb' : 84.468, 'Sr' : 87.62, 'Y' : 88.906, 'Zr' : 91.224,\
                 'Nb' : 92.906, 'Mo' : 95.95, 'Tc' : 98.907, 'Ru' : 101.07,\
                 'Rh' : 102.906, 'Pd' : 106.42, 'Ag' : 107.868, 'Cd' : 112.414,\
                 'In' : 114.818, 'Sn' : 118.711, 'Sb' : 121.760, 'Te' : 126.7,\
                 'I' : 126.904, 'Xe' : 131.294, 'Cs' : 132.905, 'Ba' : 137.328,\
                 'La' : 138.905, 'Ce' : 140.116, 'Pr' : 140.908, 'Nd' : 144.243,\
                 'Pm' : 144.913, 'Sm' : 150.36, 'Eu' : 151.964, 'Gd' : 157.25,\
                 'Tb' : 158.925, 'Dy': 162.500, 'Ho' : 164.930, 'Er' : 167.259,\
                 'Tm' : 168.934, 'Yb' : 173.055, 'Lu' : 174.967, 'Hf' : 178.49,\
                 'Ta' : 180.948, 'W' : 183.84, 'Re' : 186.207, 'Os' : 190.23,\
                 'Ir' : 192.217, 'Pt' : 195.085, 'Au' : 196.967, 'Hg' : 200.592,\
                 'Tl' : 204.383, 'Pb' : 207.2, 'Bi' : 208.980, 'Po' : 208.982,\
                 'At' : 209.987, 'Rn' : 222.081, 'Fr' : 223.020, 'Ra' : 226.025,\
                 'Ac' : 227.028, 'Th' : 232.038, 'Pa' : 231.036, 'U' : 238.029,}

class Molecule:
    """
    A class to represent molecule containing all important attributes of a molecule like coordinates, 
    elements or the represenation as a graph, for example.

    Args:
            geometry (np.ndarray): cartesian coordinates of the molecule
            elements (np.ndarray): chemical elements of the atoms in the molecule
            n_atoms (int): number of atoms in the molecule
            cn_matrix (np.ndarray): matrix representing the bonded atomis
            graph (dict): graph represanting the molecule
            ring (list): list of list, representing a ring and the atoms in that ring with their indices.
            double_bonds: list of list containing indices of carbon atoms that are part of a C=C double bond

    Methods:
            as_graph(): Calculates the molecular graph for a given geometry and elements in a given molecule.
            get_atomic_charges():  Gets nuclei charges for each atom in molecule as list.
            calculate_coordination_numbers(): Calculates coordination number for each atom in input geometry.
            detect_rings(): Detects atomic rings in molecular graph.
            atom_in_ring(i: int): Checks if ith atom is part of same ring system of the molecule.
            detect_geometry(): Identifies one the ideal geometries that is most similiar input geomtry with first atom in geometry is the center atom.
            idealize_geometry(): Transforms the input geometry to a geometry with ideal angles and dihedrals.
            calculate_chirality_index(integer: bool): Calculates the chirality index for a given atom in a molecule. 

    """

    def __init__(self, geometry: np.ndarray , elements: np.ndarray, n_atoms: int, Ring = False, Double_Bond = False) -> None:
        """
        Constructs all the necassary attributes for the molecule object. 

        Args:
            geometry (np.ndarray): cartesian coordinates of the molecule
            elements (np.ndarray): chemical elements of the atoms in the molecule
            n_atoms (int): number of atoms in the molecule
            Detect_Rings_and_Double_Bonds (bool, optional): If true, ring and double bonds in molecule are automatically detected. Defaults to False.
        """
        self.geometry = geometry

        self.elements = elements

        self.masses = [atomic_masses[element] for element in elements]

        self.n_atoms = n_atoms

        self.cn_matrix = Coordination(self.geometry, self.elements).calculate_coordination_number_matrix()

        self.graph = self.as_graph()

        a = [[1  if j in self.graph[i] else 0 for j in range(self.n_atoms)] for i in range(self.n_atoms)]

        if Ring == True:

            self.rings = self.detect_rings()

        if Double_Bond == True:

            starttime = timeit.default_timer()

            #self.bo_matrix = Coordination(self.geometry, self.elements).calculate_bond_order_matrix()

            average_bond_order = []

            for i in range(n_atoms):

                cn = np.sum(self.cn_matrix[i])

                vn = 0

                j = 0

                valences = atomic_valences[self.elements[i]]

                while cn > vn:

                    if j < len(valences):

                        vn = valences[j]

                        j += 1

                    else:
                        break

                if cn != 0:
                    average_bond_order.append(vn/cn)
                else:
                    average_bond_order.append(0)  

            self.bond_order = average_bond_order
            
            
            self.double_bonds = self.detect_double_bonds()


    def as_graph(self) -> dict:
        """
        Calculates the molecular graph for a given geometry and elements in a given molecule.

        Returns:
            dict: graph representing the atoms that form a bond, key atom forms a bond with the atom 
            representated as indices in the corresponding list
        """        

        molecule_graph = {i:[x[0] for x in np.argwhere(self.cn_matrix[i] == 1)] for i in range(self.n_atoms)}

        return molecule_graph

    def get_atomic_charges(self) -> None:

        """
        Gets nuclei charges for each atom in molecule as list.
        """        

        charges = np.array([atomic_charges_in_pse[element] for element in self.elements])

        self.atomic_charges = charges

    def calculate_coordination_numbers(self) -> None:
        """
        Calculates coordination number for each atom in input geometry.
        """        

        coordination_numbers =  np.array([np.sum(row) for row in self.cn_matrix])

        self.coordination_numbers = coordination_numbers


    def detect_rings(self) -> list:
        """
        Detects atomic rings in molecular graph. 

        Returns:
            list: list of list, representing a ring and the atoms in that ring with their indices. 

        """        

        
        G = nx.Graph()

        G.add_nodes_from(np.arange(self.n_atoms))

        edges = []

        for i in range(self.n_atoms):

            for j in self.graph[i]:

                edges.append((i,j))

        G.add_edges_from(edges)

        l = nx.cycle_basis(G)

        #cleaned_cycles = []
        #while len(l)>0:
        #    first, *rest = l
        #    first = set(first)

        #    lf = -1
        #    while len(first)>lf:
        #        lf = len(first)

        #        rest2 = []
        #        for r in rest:
        #            if len(first.intersection(set(r)))>0:
        #                first |= set(r)
        #            else:
        #                rest2.append(r)     
        #        rest = rest2

        #    cleaned_cycles.append(first)

        #    l = rest

        return l

        #return [list(x) for x in cleaned_cycles]

        #G.add_nodes_from()

        #print(MolecularGraph(self.graph).detect_unique_cycle())

        #return MolecularGraph(self.graph).detect_cycle(0, self.graph[0][0])

    def detect_double_bonds(self) -> list:
        """
        Detects the carbon atoms that are part of a C=C double bond in the given molecule. 
        Returns:
            list:  list of list containing indices of carbon atoms that are part of a C=C double bond
        """

        selected_carbons = [i for i in range(self.n_atoms) if (self.elements[i] == "C") and (len(self.graph[i])== 3)]
    
        filtered_graph = [self.graph[i] for i in selected_carbons]

        double_bonds = []

        for i in range(len(filtered_graph)):

            for bonded_to_ith_atom in filtered_graph[i]:

                if bonded_to_ith_atom in selected_carbons:

                    #if (self.atom_in_ring_for_double_bond(selected_carbons[i]) == False) or (self.atom_in_ring_for_double_bond(bonded_to_ith_atom) == False):
                    
                    double_bonds.append(sorted((selected_carbons[i], bonded_to_ith_atom)))
        
        double_bonds = [list(x) for x in set(tuple(x) for x in double_bonds)]

        return double_bonds

    def atom_in_ring_for_double_bond(self,  atom: int) -> bool:
        """
        Checks if atom is part of same ring system  as the other_ring_atom.

        Args:
            other_ring_atom (int): atomic index of atom that is in ring
            i (int): atomic indices

        Returns:
            bool:  if atom part of ring system function returns True else False, bool
        """

        in_ring = False

        for ring in self.rings:

            if atom in ring:
                
                in_ring = True

        return in_ring

    def atom_in_ring(self, other_ring_atom: int, atom: int) -> bool:
        """
        Checks if atom is part of same ring system  as the other_ring_atom.

        Args:
            other_ring_atom (int): atomic index of atom that is in ring
            i (int): atomic indices

        Returns:
            bool:  if atom part of ring system function returns True else False, bool
        """

        rings = []

        for ring in self.rings:

            if other_ring_atom in ring:        

                rings.append(ring)

        rings = [j for sub in rings for j in sub]

        in_ring = False

        if atom in rings:

            in_ring = True

        return in_ring
        

    def detect_geometry(self) -> str:
        """
        Identifies one the ideal geometries that is most similiar input geomtry with first atom in geometry is the center atom.

        Returns:
            str: name for the best fitted geometry
        """        

        soap_desc = SOAP(species=[ "C", "H"], rcut=2, nmax=5, lmax=4, crossover=False)

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'soap_ideal_geometry.json')) as json_file:

            ideal_soap = json.load(json_file)

        rescaled_geometry = Geometry_in_XYZ(self.geometry, self.elements).rescale_bonds()
        
        element_dummies = ["H"] * self.n_atoms
        
        element_dummies[0] = "C"

        molecule = Atoms("".join(element_dummies), rescaled_geometry)

        soap = soap_desc.create(molecule, positions=[0])[0]

        comparison_to_soaps = {key: Vector(soap, ideal_soap[key]["soap"]).calculate_distance() for key in ideal_soap if int(len(ideal_soap[key]["geometry"])/3) == self.n_atoms}

        best_fit = min(comparison_to_soaps, key=comparison_to_soaps.get)

        return best_fit.replace(".xyz", "")


    def idealize_geometry(self, best_fit: str, new_distances_based_on_rank: list) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals.

        Args:
            best_fit (str): ideal geometry, one of: linear_cn1, linear_cn2, bent, trigonal_planar, tetrahedral, trigonal_pyramidal, 
                trigonal_bipyramidal, octahedral, seesaw, t_shaped, trigonal_planar, square_pyramidal, square_planar
            new_distances_based_on_rank (list): rank for the groups around center atom.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """ 

        _ , distance_idx, actual_angles, angles_idx, actual_dihedrals, dihedrals_idx = Geometry_in_XYZ(self.geometry, self.elements).write_zmatrix()

        with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'ideal_geometries.json')) as json_file:

            ideal_geometries = json.load(json_file)

        ideal_angles = [min(ideal_geometries[best_fit]["angles"], key=lambda x:abs(x-angle)) for angle in actual_angles]

        ideal_dihedral_angle = [min(ideal_geometries[best_fit]["dihedral"], key=lambda x:abs(x-angle)) for angle in actual_dihedrals]

        idealized_geometry = Geometry_in_ZMatrix(self.elements, distance_idx, new_distances_based_on_rank,  angles_idx, ideal_angles, dihedrals_idx, ideal_dihedral_angle).write_xyz()

        return idealized_geometry

    
    def calculate_chirality_index(self, integer=True) -> float:
        """
        Calculates the chirality index for a given atom in a molecule.
        Args:
            integer (bool, optional): [description]. Defaults to True.

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """        

        G = 0

        #print(self.geometry)

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                for k in range(self.n_atoms):

                    for l in range(self.n_atoms):  

                        if (i != j) and (k != l) and (i != l) and (j != k):

                            u_ij = Vector(self.geometry[i], self.geometry[j]).unit_vector()

                            u_kl = Vector(self.geometry[k], self.geometry[l]).unit_vector()

                            u_il = Vector(self.geometry[i], self.geometry[l]).unit_vector()

                            u_jk = Vector(self.geometry[j], self.geometry[k]).unit_vector()

                            u_ijklil = np.dot(np.cross(u_ij, u_kl), u_il)

                            u_ijjk = np.dot(u_ij, u_jk)

                            u_jkkl = np.dot(u_jk, u_kl)

                            G += atomic_masses[self.elements[i]]*atomic_masses[self.elements[j]]*atomic_masses[self.elements[k]]*atomic_masses[self.elements[l]]*u_ijklil*u_ijjk*u_jkkl

        if integer == False:

            return G    

        else:

            print(G)

            if G > 0.1:

                return 1

            elif G < -0.1:

                return -1

            else:

                return 0

    def calc_spat_product(self, rank: list):

        """
        Calculates the chirality index for a given atom in a molecule based on the spat product.
        Args:
            rank (list, optional): rank indices for substituents

        Returns:
            int: chirality index, 0 (achiral), 1 or -1 (chiral)
        """ 
        
        G = 0

        sorted_rank = sorted(rank)

        masses_rank = {value: [i for i in range(len(rank)) if rank[i] == value] for value in sorted(set(rank))}

        for l in masses_rank[sorted_rank[0]]:

            for i in masses_rank[sorted_rank[-1]]:

                if i != l:

                    for j in masses_rank[sorted_rank[-2]]:

                        if j != i and j != l:

                            for k in masses_rank[sorted_rank[-3]]:

                                if k != j and k != i and k != l:

                                    G += np.dot(np.cross(self.geometry[i], self.geometry[j]), self.geometry[k])

        if G > 0.01:
            return 1

        elif G <  -0.01:

            return -1

        else:

            return 0

    def calc_volume(self):
        
        matrix = []

        print(self.geometry)

        for i in range(1, self.n_atoms):

            u_i0 = Vector(self.geometry[i], self.geometry[0]).distance_vector()

            print(u_i0)

            matrix.append(u_i0)

        return np.linalg.det(matrix)
        
    
            




        

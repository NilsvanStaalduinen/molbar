import numpy as np
from molbar.helper.vector import Vector
import networkx as nx
import os 
import json

class DummyAtoms:  
    """
    Class to find and add dummy atoms in a molecular geometry. Dummy atoms are added to n_atoms, atoms, geometry and graph. 
    Dummy atoms are found for adjacent atoms of a metall, that are connected by double or triple bonds and rather close to 
    the metall (dist < 3/2 r_cov_a+r_cov_b).
    
    Methods:
    update_properties(): Generates the final properties of the molecule involving dummy atoms if necessary. 
    add_dummy_atom(): Adds dummy atom to n_atoms, atoms, geometry and graph; based on merged_pair_atoms and metall_index.
    find_connected_multi_bonds(): Constructs nx.Graph with nodes as all atoms, but only double bond and triple bond edges. 
        Finds nodes that are connected by double bonds or triple bonds continously. 
    find_dummy_atoms(): Finds atoms that can be represented by one dummy atom: adjacent atoms of metalls, that are connected by double or triple bonds and rather close to the metall (dist < 3/2 r_cov_a+r_cov_b)
    """

    def __init__(self, metall_indices: list, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, graph: dict, double_bonds: list, triple_bonds: list) -> None:
        """      
        Constructs all the necassary attributes to add dummy atoms to a molecule. 

        Args:
            metall_indices (int): 
            n_atoms (int): number of atoms (without dummy atoms)
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray):cartesian coordinates of the molecule (without dummy atoms)
            graph (dict): dict describing the molecular graph with atomic index as key and list of adjacency matrix as value.
            double_bonds (list): list of atomic indices involved in double bonds
            triple_bonds (list): list of atomic indices involved in triple bonds
        """

        self._natoms = n_atoms

        self._geometry = geometry 
             
        self._atoms = atoms

        self._graph = graph

        self._metall_indices = metall_indices

        self.double_bonds = double_bonds

        self.triple_bonds = triple_bonds

        self.connected_multi_bonds = self.find_connected_multi_bonds()

        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

    
    def update_properties(self):
        """
        Generates the final properties of the molecule involving dummy atoms if necessary. 

        Returns:
            tuple: updated molecular properties so that they include dummy atoms (number of atoms, cartesian 
            coordinates, chemical symbols, graph (as a dict)
        """        

        self.final_geometry = self._geometry.tolist()

        self.final_natoms = self._natoms

        self.final_atoms = self._atoms.tolist()

        self.final_graph = self._graph.copy()

        for metall_index in self._metall_indices:

            adjacent_atoms = np.array(self._graph[metall_index])

            local_geometry = self._geometry[np.concatenate(([metall_index], adjacent_atoms))]

            local_n_atoms = len(local_geometry)

            merged_atom_groups = self.find_dummy_atoms(local_n_atoms, local_geometry, metall_index, adjacent_atoms)

            for merged_pair in merged_atom_groups:

                self.add_dummy_atom(merged_pair, metall_index)

        return self.final_natoms, np.array(self.final_geometry), np.array(self.final_atoms), self.final_graph

    
    def add_dummy_atom(self, merged_pair: list, metall_index: int):
        """
        Adds dummy atom to n_atoms, atoms, geometry and graph; based on merged_pair_atoms and metall_index
        Args:
            merged_pair (list): lists of atoms that can be merged. 
            metall_index (int): atomic index of a metall, 
            merged pair atoms are connected to this atom via the dummy atom in the end. 

        """

        geometry_to_be_merged = self._geometry[merged_pair]

        merged_geometry = np.mean(geometry_to_be_merged, axis=0).tolist()

        self.final_geometry.append(merged_geometry)

        self.final_atoms.append("X")

        self.final_natoms += 1

        for merged_atom in merged_pair:

            self.final_graph[merged_atom] =  [atom for atom in self.final_graph[merged_atom] if atom != metall_index] + [self.final_natoms-1]
        
        self.final_graph[self.final_natoms-1] = [metall_index] + merged_pair

        self.final_graph[metall_index] = [atom for atom in self.final_graph[metall_index] if atom not in merged_pair] + [self.final_natoms-1]
    

    def find_connected_multi_bonds(self):
        """
        Constructs nx.Graph with nodes as all atoms, but only double bond and triple bond edges. 
        Finds nodes that are connected by double bonds or triple bonds continously. 

        Returns:
            list: list of list with connected nodes via multi_bonds
        """        

        multibonded_graph = nx.Graph()

        multibonded_atoms = np.unique(self.double_bonds).tolist()+np.unique(self.triple_bonds).tolist()

        multibonded_graph.add_nodes_from(multibonded_atoms)

        multibonded_graph.add_edges_from(self.double_bonds)

        multibonded_graph.add_edges_from(self.triple_bonds)

        return [list(c) for c in nx.connected_components(multibonded_graph)]


    def find_dummy_atoms(self, local_n_atoms: int, local_geometry: np.ndarray, metall_index: int, adjacent_atoms: np.ndarray):

        """
        Finds atoms that can be represented by one dummy atom: adjacent atoms of metalls, that are connected by double or triple bonds
         and rather close to the metall (dist < 3/2 r_cov_a+r_cov_b)

        Returns:
            list: list of list with atomic indices that can be represented by dummy atoms. w
        """        
        
        all_pairs = []

        for i in range(1, local_n_atoms):

            for j in range(1, local_n_atoms):

                if j > i:

                    angle = Vector(local_geometry[[i,0,j]]).calculate_angle()

                    if (angle < 70.):

                        visited_atoms = np.array([i,j])

                        is_in_mb_path = [True if all(i in path for i in list(adjacent_atoms[visited_atoms-1])) else False for path in self.connected_multi_bonds]

                        path_index = [i for i, x in enumerate(is_in_mb_path) if x]

                        path = self.connected_multi_bonds[path_index[0]]

                        merged_path = []

                        for atom in path:

                            dist =  Vector(self._geometry[[metall_index, atom]]).calculate_distance()

                            r_cov = self.covalent_radii[self._atoms[atom]] + self.covalent_radii[self._atoms[metall_index]]

                            if dist < 3/2*r_cov:

                                merged_path.append(atom)

                        all_pairs.append(merged_path)

        return [list(x) for x in set(tuple(x) for x in all_pairs)]




            







    
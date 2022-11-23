import numpy as np
import networkx as nx
from molbar.helper.dummyatoms import DummyAtoms

class MolecularGraph:   
    """
    A class to represent the molecule as a graph.

    Methods:
        get_properties(): Generates the final properties of the molecule/molecular graph involving dummy atoms if necessary. -> tuple
        get_refined_cn_matrix(): Add dummy atoms to adjacency matrix -> np.ndarray
        get_topology_cn_matrix(): Refine adjacency matrix so that eta coordinations are included which might not be identified by bond orders. -> np.ndarray 
        This matrix is only used for the topology barcode. 
        construct_graph(): Constructs the nx.Graph() based on a list of vertices. -> nx.Graph
        get_distance(): Gets the graph distances between the vertices key and partner. -> int
        calculate_distance_matrix(): Calculates the graph distance matrix based on self._nx_graph including all atoms in the molecular graph. -> np.ndarray
        detect_rings(): Detects atomic rings in molecular graph. -> list
        get_minimum_ring_size_per_atom(): Determines the smallest ring each ring atom is part of. -> list
        set_up_queue(): Sets up the queue for a ring vertex to initiate ring detection. -> list
        get_ring_basis_with_smallest_rings(): Removes redundant ring systems. Definition of a ring: The shortest path from an initial ring atom back to itself with a minimum ring size of 3. -> list 
    """

    def __init__(self, n_atoms: int, geometry: np.ndarray, atoms: np.ndarray, double_bonds: list, triple_bonds: list, cn_matrix: np.ndarray, metall_indices: np.ndarray) -> None:
        """
        Constructs all the necassary attributes for the MolecularGraph object. 

        Args:
            n_atoms (int): number of atoms (without dummy atoms)
            geometry (np.ndarray):cartesian coordinates of the molecule (without dummy atoms)
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            double_bonds (list): list of atomic indices involved in double bonds
            triple_bonds (list): list of atomic indices involved in triple bonds
            cn_matrix (np.ndarray): coordination number matrix/adjacency matrix
            metall_indices (np.ndarray): atomic indices that are metalls 
        """

        self._pre_cn_matrix = cn_matrix

        self._metall_indices = metall_indices       
        
        pre_graph = {i: [x[0] for x in np.argwhere(cn_matrix[i] == 1)] for i in range(n_atoms)}

        self.n_atoms, self.geometry, self.atoms, self.graph = DummyAtoms(metall_indices, n_atoms, atoms, geometry, pre_graph, double_bonds, triple_bonds).update_properties()

        self._nx_graph = self.construct_graph(self.graph)
    
    def get_properties(self) -> tuple:
        """
        Generates the final properties of the molecule/molecular graph involving dummy atoms if necessary. 

        Returns:
            tuple: updated molecular properties so that they include dummy atoms (number of atoms, cartesian 
            coordinates, chemical symbolds, graph (as a dict), adjacency matrix (including dummy atoms) and 
            refined adjacency matrix without dummy atoms), distance matrix and ring indices.
        """

        distances = self.calculate_distance_matrix(self._nx_graph, self.n_atoms)

        rings = self.detect_rings()

        cn_matrix = self.get_refined_cn_matrix()

        topology_matrix = self.get_topology_cn_matrix()

        return self.n_atoms, self.geometry, self.atoms, self.graph, cn_matrix, topology_matrix, distances, rings

    def get_refined_cn_matrix(self) -> np.ndarray:
        """
        Adds dummy atoms to adjacency matrix.
    
        Returns:
            np.ndarray: updated adjacency matrix including dummy atoms.
        """        

        matrix = np.zeros((len(self.graph.keys()), len(self.graph.keys())))

        for key in self.graph.keys():

            for adjacent_atom in self.graph[key]:

                matrix[key, adjacent_atom] = 1

        return matrix

    def get_topology_cn_matrix(self) -> np.ndarray:
        """
        Refine adjacency matrix so that eta coordinations are included which might not be identified by bond orders. 
        This matrix is only used for the topology barcode. 

        Returns:
            np.ndarray: adjacency matrix for topology barcode
        """        

        topology_matrix = self._pre_cn_matrix.copy()

        for key in self.graph.keys():

            if self.atoms[key] == "X":

                metall_atoms_connected_to_X = np.intersect1d(self.graph[key], self._metall_indices)

                for atom in self.graph[key]:

                    for metall in metall_atoms_connected_to_X:

                        if atom != metall:

                            topology_matrix[atom, metall] = 1 

                            topology_matrix[metall, atom] = 1 

        return topology_matrix


    def construct_graph(self, graph: dict) -> nx.Graph:
        """
        Constructs the nx.Graph() based on a list of vertices.

        Args:
            vertices (np.ndarray): list of vertices to include in the graph

        Returns:
            nx.Graph: constructed nx.Graph object to represent a molecule as a graph.
        """

        nx_graph = nx.Graph()

        nx_graph.add_nodes_from(graph.keys())

        edges = [(i, j) for i in graph.keys() for j in graph[i] if (j > i) & (j in graph.keys())]

        nx_graph.add_edges_from(edges)

        return nx_graph

    def get_distance(self, key: int, partner: int) -> int:
        """
        Gets the graph distances between the vertices key and partner. 

        Args:
            key (int)): first vertex (key in self.distances (dict))
            partner (int): second vertex (element in distance array for key in self.distances)

        Returns:
            int: graph distance
        """        
        try:

            return self.distances[key][partner]

        except KeyError:

            return 9999999


    def calculate_distance_matrix(self, nx_graph, natoms) -> np.ndarray:
        """
        Calculates the graph distance matrix based on self._nx_graph including all atoms in the molecular graph.

        Args:
            vertices (np.ndarray): list of vertices to include in the graph.
        
        Returns: 

            np.ndarray: distance matrix
        """

        self.distances = dict(nx.all_pairs_shortest_path_length(nx_graph))

        distance_matrix = np.array([[self.get_distance(vertex, i) for i in range(natoms)] for vertex in self.distances.keys()])

        return distance_matrix

    def detect_rings(self) -> list:
        """
        Detects all possible atomic rings in a molecular graph. Definition of ring: A shortest path from an initial ring atom back to itself with a minimum ring size of 3. 
        Note that rings with metall elements are not allowed. 

        Returns:
            list: list of list, representing a ring and the atoms in that ring with their indices. 
        """
        
        shorter_ring_basis  = []

        artificial_atoms = np.array(np.where(self.atoms == "X")).flatten()

        nx_graph_for_ring_detection = self._nx_graph.copy()

        for atom in artificial_atoms:

            nx_graph_for_ring_detection.remove_node(atom)
            
        self.cycle_basis = nx.cycle_basis(nx_graph_for_ring_detection)

        ring_atoms = list(set([atom for cycle in self.cycle_basis for atom in cycle]))

        atoms_smallest_ring_length = self.get_minimum_ring_size_per_atom(ring_atoms)

        for atom in ring_atoms:

            atoms_queue = self.set_up_queue(atom, ring_atoms)

            while len(atoms_queue) > 0:

                current_ring = atoms_queue[-1].copy()
                
                latest_atom = current_ring[-1]

                del atoms_queue[-1]

                for adjacent_atom in self.graph[latest_atom]:

                    if (adjacent_atom not in ring_atoms):

                        continue
                    
                    elif (adjacent_atom == atom) & (len(current_ring) > 2):

                        for new_ring_atom in current_ring:

                            if atoms_smallest_ring_length[new_ring_atom] > len(current_ring):

                                atoms_smallest_ring_length[new_ring_atom] = len(current_ring)

                        shorter_ring_basis.append(current_ring)

                    elif adjacent_atom in current_ring:

                        continue

                    if (len(current_ring) > atoms_smallest_ring_length[atom]):

                        continue
                    
                    expanded_ring = list(np.concatenate((current_ring, [adjacent_atom])))

                    if (sorted(expanded_ring) not in [sorted(x) for x in shorter_ring_basis]):

                        atoms_queue.append(expanded_ring)

        return self.get_ring_basis_with_smallest_rings(shorter_ring_basis, atoms_smallest_ring_length)


    def get_minimum_ring_size_per_atom(self, all_ring_atoms: list) -> dict:
        """
        Determines the smallest ring each ring atom is part of. 

        Args:
            all_ring_atoms (list): list of all atoms that are part of ring. 

        Returns:
            dict: dictionary containing the smallest ring size (value of dict) one atom (key of dict) is part of. 
        """        

        minimum_ring_size_per_atom = {key: 999999 for key in all_ring_atoms}

        for atom in all_ring_atoms:

            for ring in self.cycle_basis:

                if (atom in ring) & (len(ring) < minimum_ring_size_per_atom[atom]):

                    minimum_ring_size_per_atom[atom] = len(ring)

        return minimum_ring_size_per_atom


    def set_up_queue(self, vertex, all_ring_atoms: list) -> list:

        """
        Sets up the queue for a ring vertex to initiate ring detection.

        Returns:
            list: queue for a ring vertex to initiate ring detection.
        """        

        queue = []

        for adjacent_atom in self.graph[vertex]:

            if adjacent_atom in all_ring_atoms:

                queue.append([vertex, adjacent_atom])

        return queue

    def get_ring_basis_with_smallest_rings(self, basis: list, minimum_ring_sizes_per_atom: dict) -> list:
        """
        Removes redundant ring systems. Definition of a ring: The shortest path from an initial ring atom back to itself with a minimum ring size of 3. 

        Args:
            basis (list): _description_
            minimum_ring_sizes_per_atom (dict): _description_

        Returns:
            list: list of list, ring basis with smallest ring sizes. 
        """


        final_ring_basis = basis.copy()

        for ring in basis:

            should_be_removed = []

            for vertex in ring:

                if (len(ring) > minimum_ring_sizes_per_atom[vertex]):

                    should_be_removed.append(True)
                
                else:

                    should_be_removed.append(False)

            if (np.array(should_be_removed).all() == True):

                final_ring_basis.remove(ring)

        return final_ring_basis

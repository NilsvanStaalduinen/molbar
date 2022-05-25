from dis import dis
from itertools import cycle
from multiprocessing.sharedctypes import Value
import numpy as np
import networkx as nx

class MolecularGraph:
    """
    A class to represent the molecule as a graph.

    Args:
        _n_atoms (int): number of atoms in graph
        graph (dict): graph represanting the molecule
        _nx_graph (nx.Graph): Networkx Graph object
        distance_matrix (np.ndarray): distance matrix representing the graph distance between two atoms, distance_matrix_ij == n , if graph distance between i and j is equal to n.
    
    Methods:
        detect_rings(): Detects atomic rings in molecular graph. -> list
        without_certain_atoms(centers: list): Removes center atoms and any connection to the center atoms in graph. -> dict
    """
    def __init__(self, cn_matrix: np.ndarray, bond_orders=[]) -> None:
        """
        Constructs all the necassary attributes for the MolecularGraph object. 

        Args:
            cn_matrix (np.ndarray): matrix representing the bonded atoms, cn_matrix_ij == 1 , if bond between i and j 
        """

        self._n_atoms = len(cn_matrix)        
        
        self.graph = {i: [x[0] for x in np.argwhere(cn_matrix[i] == 1)] for i in range(self._n_atoms)}

        self._nx_graph = nx.Graph()

        self._nx_graph.add_nodes_from(np.arange(self._n_atoms))

        edges = []

        for i in range(self._n_atoms):

            for j in self.graph[i]:

                if j > i: 

                    edges.append((i, j))

        self._nx_graph.add_edges_from(edges)

        distances_dict = dict(nx.all_pairs_shortest_path_length(self._nx_graph))

        distance_matrix = []

        for _, distances in distances_dict.items():

            distances_row = []

            for i in range(self._n_atoms):

                try:

                    distances_row.append(distances[i])

                except KeyError:

                    distances_row.append(9999999)

            distance_matrix.append(distances_row)
        
        self.distance_matrix = np.array(distance_matrix)


    def detect_rings(self) -> list:
        """
        Detects atomic rings in molecular graph. 

        Returns:
            list: list of list, representing a ring and the atoms in that ring with their indices. 
        """
        cycle_basis = nx.cycle_basis(self._nx_graph)

        all_ring_atoms = set([atom for cycle in cycle_basis for atom in cycle])

        cycles = []

        not_yet_visited_ring_atoms = list(all_ring_atoms.copy())

        while len(not_yet_visited_ring_atoms) > 0:

            atom = not_yet_visited_ring_atoms[0]

            for adjacent_atom in self.graph[atom]:

                if (adjacent_atom in all_ring_atoms):

                    cut_graph = self._nx_graph.copy()

                    cut_graph.remove_edge(atom, adjacent_atom)

                    try:

                        shorter_cycle = nx.shortest_path(cut_graph, source=adjacent_atom, target=atom)

                        cycles.append(shorter_cycle)

                        for visited_atom in shorter_cycle:

                            try:

                                not_yet_visited_ring_atoms.remove(visited_atom)

                            except ValueError:

                                pass

                    except nx.NetworkXNoPath:

                        pass

        shortest_cycle_basis = []

        for cycle in cycles:

            new_cycle = True

            for shortest_cycle in shortest_cycle_basis:

                if sorted(cycle) == sorted(shortest_cycle):

                    new_cycle = False

                    break

            if new_cycle == False:

                continue

            else:
                shortest_cycle_basis.append(cycle)

        return shortest_cycle_basis

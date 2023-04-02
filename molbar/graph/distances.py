import numpy as np
import networkx as nx

class Distances:

    def calculate_distance_matrix(self) -> np.ndarray:
        """
        Calculates the graph distance matrix based on self._nx_graph including all atoms in the molecular graph.
    
        """

        # Calculates distances between all vertices in the molecular graph and stores them in a dictionary
        self.distances = dict(nx.all_pairs_shortest_path_length(self.nx_graph))

        # Creates a distance matrix from the dictionary
        distance_matrix = np.array([[self.get_distance(vertex, i) for i in range(self.n_atoms)] for vertex in sorted(self.distances.keys())])

        self.distance_matrix = distance_matrix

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
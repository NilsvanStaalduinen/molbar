import numpy as np
import networkx as nx
from molbar.graph.distances import Distances
from molbar.graph.cycle import Cycles
from molbar.graph.bonds import Bonds

class ODGraph(Bonds, Distances, Cycles):

    def define_molecular_graph(self) -> None:
        """
        Defines the one-dimensional molecular graph of the molecule.
        """
        # get the graph dictionary
        self.get_graph_dict()
        # get the bond orders aka edge weights
        self.get_bond_orders()
        # construct the graph as nx graph object
        self.construct_graph()
        # calculate the graph distance matrix
        self.calculate_distance_matrix()
        # detect cycles in the graph
        self.detect_cycles()
        # get the shortest path between all atoms
        del self.nx_graph

    def get_graph_dict(self):
        """
        Constructs a graph dictionary from the connectivity matrix.
        """

        self.graph = {i: [x[0] for x in np.argwhere(
            self.cn_matrix[i] == 1)] for i in range(self.n_atoms)}

    def construct_graph(self):
        """
        Constructs a NetworkX graph object using the graph dictionary.
        """

        nx_graph = nx.Graph()

        # add nodes aka atoms from the graph dictionary
        nx_graph.add_nodes_from(self.graph.keys())

        # add edges from the graph dictionary
        edges = [(i, j) for i in self.graph.keys()
                 for j in self.graph[i] if (j > i) & (j in self.graph.keys())]
        # add edges to the graph
        nx_graph.add_edges_from(edges)
        # store the nx graph as an attribute
        self.nx_graph = nx_graph

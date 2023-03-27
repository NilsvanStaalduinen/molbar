import numpy as np
import networkx as nx
from molbar.graph.coordination import Coordination
from molbar.graph.distances import Distances
from molbar.graph.rings import Rings
from molbar.graph.bonds.bonds import Bonds
# from molbar.helper.dummyatoms import DummyAtoms


class ODGraph(Coordination, Bonds, Rings):

    def __init__(self) -> None:

        Coordination.__init__(self)

        Bonds.__init__(self)

        #self.single_bonds = []

        #self.double_bonds = []

        #self.triple_bonds = []

        self.get_graph_dict()

        self.construct_graph(self.graph)

        self.distance_matrix = Distances(self.n_atoms, self.nx_graph).distance_matrix

        Rings.__init__(self)

        self.del_od_graph_variables()

    def del_od_graph_variables(self):

        del self.nx_graph

    def get_graph_dict(self):

        self.graph = {i: [x[0] for x in np.argwhere(
            self.cn_matrix[i] == 1)] for i in range(self.n_atoms)}

    def construct_graph(self, graph: dict) -> nx.Graph:

        nx_graph = nx.Graph()

        nx_graph.add_nodes_from(graph.keys())

        edges = [(i, j) for i in graph.keys()
                 for j in graph[i] if (j > i) & (j in graph.keys())]

        nx_graph.add_edges_from(edges)

        self.nx_graph = nx_graph

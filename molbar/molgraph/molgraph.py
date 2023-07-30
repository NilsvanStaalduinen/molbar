import networkx as nx
import numpy as np
from molbar.io.filereader import FileReader
from molbar.molgraph.nodes.nodes import Nodes 
from molbar.molgraph.edges.edges import Edges
from molbar.molgraph.edges.coordination import Coordination
from molbar.molgraph.edges.bond_order import BondOrder
from molbar.molgraph.cycles import Cycle
from molbar.molgraph.nodes.vsepr import VSEPR
from molbar.molgraph.edges.dihedral import Dihedral
from molbar.molgraph.nodes.priorities import Priorities


class MolGraph(nx.Graph, FileReader, Nodes, Edges, Coordination, BondOrder, Priorities,  Cycle, VSEPR, Dihedral):

    def __init__(self, data=None, **attr):

        super().__init__(data, **attr)

    def from_file(self, filepath: str):

        self.filepath = filepath

        self.element_data = self.load_data()

        n_atoms, geometry, atoms = self.read_file()

        nodes = list(range(n_atoms))

        for node, coordinate, element in zip(nodes, geometry, atoms):

            element_data = self.get_data_for_element(element)

            self.add_node(node, coordinates=coordinate, elements=element, visible=True, **element_data)

    def from_coordinates(self, coordinates, elements):

        assert len(coordinates) == len(elements), "geometry and atoms must have the same length"

        nodes = list(range(len(coordinates)))

        for node, coordinate, element in zip(nodes, coordinates, elements):

            element_data = self.get_data_for_element(element)

            self.add_node(node, coordinates=coordinate, elements=element, visible=True, **element_data)

    def return_n_atoms(self, include_all=False):
        
        if include_all:
            
            return self.number_of_nodes()
        
        return len([node for node, data in self.nodes(data=True) if data.get("visible") == True])
    
    
    def return_cn_matrix(self, include_all=False):

        if include_all:

            return nx.to_numpy_array(self)
        else:

            nodes = self.return_visible_nodes()

            cn_matrix = np.zeros((len(nodes), len(nodes)))

            for node1, node2, data in self.edges(data=True):

                if data["visible"] == True:

                    if (node1 in nodes) and (node2 in nodes):

                        cn_matrix[nodes.index(node1), nodes.index(node2)] = 1

                        cn_matrix[nodes.index(node2), nodes.index(node1)] = 1

            return cn_matrix
        
    def get_degree(self, include_all=False):

        if include_all:

            return np.array([degree for node, degree in self.degree()])
        
        subgraph = nx.Graph()

        subgraph.add_nodes_from(self.return_visible_nodes())

        subgraph.add_edges_from(self.return_visible_edges(nodes_visible=True))
        
        return np.array([degree for node, degree in subgraph.degree()])
    

    def connected_components(self):

        visible_edges = self.return_visible_edges(nodes_visible=True)

        subgraph = nx.Graph()

        subgraph.add_nodes_from(self.return_visible_nodes())

        subgraph.add_edges_from(visible_edges)

        connected_components = list([list(fragment) for fragment in nx.connected_components(subgraph)])
        
        connected_components = [(fragment, len(fragment), len(self.return_adjacent_nodes(core_nodes=fragment, is_adjacent_visible=False))) for fragment in connected_components]

        sorted_components = sorted(connected_components, key=lambda x: (x[1], x[2]), reverse=True)

        return [fragment[0] for fragment in sorted_components]
            
    def rigid_fragmentation(self, include_all=False):

        if include_all:

            self.set_nodes_visible(include_all=True)

        self.set_edges_unvisible(attributes=["bo", "cycle_id"], values=[1, None])

        fragments = self.connected_components()

        self.set_edges_visible(include_all=True)

        fragment_id = 0

        for fragment in fragments:

            self.set_nodes_visible(visible_nodes=fragment)

            if len(fragment) == 1:

                degree = len(self.return_adjacent_nodes(core_nodes=fragment, is_adjacent_visible=False))

                if degree == 1:

                    continue

            self.add_node_data(attribute="fragment_id", new_data=[fragment_id]*len(fragment))

            fragment_id += 1

        self.set_nodes_visible(include_all=True)


if __name__ == "__main__":

    molgraph = MolGraph()

    molgraph.from_file(filepath="/Users/nilsvanstaalduinen/molbar/example/ferrocene.xyz")

    molgraph.define_edges()

    molgraph.set_nodes_visible(include_all=True)

    molgraph.assign_bond_orders()

    molgraph.set_nodes_visible(include_all=True)
    
    molgraph.calculate_priorities()

    molgraph.detect_cycles()

    molgraph.set_nodes_visible(include_all=True)

    molgraph.classify_nodes_geometry(is_adjacent_visible=True)

    molgraph.constrain_nodes_angles(is_adjacent_visible=True)

    molgraph.set_nodes_visible(include_all=True)
 
    molgraph.add_db_dihedral_constraints()


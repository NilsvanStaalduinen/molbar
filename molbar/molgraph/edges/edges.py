import numpy as np
import networkx as nx
from collections.abc import Iterable

class Edges:

    def __init__(self) -> None:
        
       pass

    def define_edges(self, include_all=False):

        edges, rij0 = self.get_edges(include_all=include_all)

        for edge in edges:

            self.add_edge(edge[0], edge[1], bo=1, visible=True, dij=rij0[edge[0]][edge[1]])


    def define_edges_from_2D(self, filepath, include_all=False):

        edges, bo, rij0 = self.get_edges_from_2D(filepath, include_all=include_all)

        for edge in edges:

            self.add_edge(edge[0], edge[1], bo=bo, visible=True, dij=rij0[edge[0]][edge[1]])


    def get_edges_from_2D(self, filepath, include_all=False):
        
        edges = []

        bo = []

        rij0 = self.define_rij0(include_all=include_all)

        return edges, bo, rij0


    def return_edges(self, attributes=None, values=None, nodes_visible=False, include_all=False):
        
        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        elif (isinstance(attributes, Iterable) and isinstance(values, Iterable)) and (isinstance(attributes, str) == False and isinstance(values, str) == False):

            assert len(attributes) == len(values), "attributes and values must have the same length"

        elif not include_all:

            raise ValueError("You must provide either (attributes and values) as str (one attribute) or as lists/np.array (several attributes) or visible_nodes as a list.")

        if include_all:

            return self.edges

        else:

            visible_nodes = self.return_visible_nodes()

            if nodes_visible:

                visible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([node in visible_nodes for node in  (node1, node2)]) and (data.get("visible") == True)]
            
            else:

                visible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if (data.get("visible") == True)]
            
            return [(node1, node2) for node1, node2, data in self.edges(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)]) and ((node1, node2) in visible_edges)]

    def return_edge_data(self, attribute, nodes_visible=False, include_all=False):

        if include_all:

            edge_data = [data.get(attribute) for node1, node2, data in self.edges(data=True)]
        
        else:

            if nodes_visible:

                visible_nodes = self.return_visible_nodes()

                edge_data = [data.get(attribute) for node1, node2, data in self.edges(data=True) if all([node in visible_nodes for node in  (node1, node2)]) and (data.get("visible") == True)]
            
            else:

                edge_data = [data.get(attribute) for node1, node2, data in self.edges(data=True) if (data.get("visible") == True)]
        
        try:

            return np.array(edge_data)

        except ValueError:

            return edge_data 
        
    def return_visible_edges(self, nodes_visible=False, include_all=False):

        if include_all:

            return self.edges
        
        else:

            if nodes_visible:

                visible_nodes = self.return_visible_nodes()

                edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([node in visible_nodes for node in  (node1, node2)]) and (data.get("visible") == True)]
            
            else:

                edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if (data.get("visible") == True)]
        
        return edges
    
    def return_unvisible_edges(self, nodes_visible=False, include_all=False):

        if include_all:

            return self.edges
        
        else:

            if nodes_visible:

                visible_nodes = self.return_visible_nodes()

                edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([node in visible_nodes for node in  (node1, node2)]) and (data.get("visible") == False)]
            
            else:

                edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if (data.get("visible") == False)]
        
        return edges

    def return_edges(self, attributes=None, values=None, nodes_visible=False, include_all=False):
        
        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        elif (isinstance(attributes, Iterable) and isinstance(values, Iterable)) and (isinstance(attributes, str) == False and isinstance(values, str) == False):

            assert len(attributes) == len(values), "attributes and values must have the same length"

        elif not include_all:

            raise ValueError("You must provide either (attributes and values) as str (one attribute) or as lists/np.array (several attributes) or visible_nodes as a list.")

        if include_all:

            return self.edges

        else:

            visible_nodes = self.return_visible_nodes()

            if nodes_visible:

                visible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([node in visible_nodes for node in (node1, node2)]) and (data.get("visible") == True)]
            
            else:

                visible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if (data.get("visible") == True)]
            
            return [(node1, node2) for node1, node2, data in self.edges(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)]) and ((node1, node2) in visible_edges)]


    def set_edges_visible(self, attributes=None, values=None, visible_edges=None, include_all=False):

        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        elif (isinstance(attributes, Iterable) and isinstance(values, Iterable)) and (isinstance(attributes, str) == False and isinstance(values, str) == False):

            assert len(attributes) == len(values), "attributes and values must have the same length"

        elif isinstance(visible_edges, Iterable) and isinstance(visible_edges, str) == False:

            pass

        elif not include_all:

            raise ValueError("You must provide either (attributes and values) as str (one attribute) or as lists/np.array (several attributes) or visible_nodes as a list.")

        if include_all:

            for edge in self.edges:

                self.add_edge(edge[0], edge[1], visible=True)

            return

        if visible_edges is not None:

            for edge in self.edges():

                self.add_edge(edge[0], edge[1], visible=False)

            for edge in visible_edges:

                self.add_edge(edge[0], edge[1], visible=True)

        elif attributes and values:

            visible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)])] 

            for edge in self.edges():

                self.add_edge(edge[0], edge[1], visible=False)

            for edge in visible_edges:

                self.add_edge(edge[0], edge[1], visible=True)

        else:

            raise ValueError("Either (attribute and value) or visible_nodes must be provided.")
        
    def set_edges_unvisible(self, attributes="", values="", include_all=False):

        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        if include_all:

            for edge in self.edges():

                self.add_edge(edge[0], edge[1], visible=False)

            return
        
        self.add_edges_from(self.edges,visible=True)

        unvisible_edges = [(node1, node2) for node1, node2, data in self.edges(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)])]

        for edge in unvisible_edges:

                self.add_edge(edge[0], edge[1], visible=False)

    def get_distance_matrix(self, include_all=False):

        if include_all:

            return nx.floyd_warshall_numpy(self)
        
        subgraph = nx.Graph()

        visible_nodes = self.return_visible_nodes()

        subgraph.add_nodes_from(visible_nodes)

        subgraph.add_edges_from(self.return_visible_edges())

        matrix = nx.floyd_warshall_numpy(subgraph)

        distances = {}

        for source in visible_nodes:

            distances[source] = {node: matrix[source, node] for node in visible_nodes}

        return distances


    def get_all_shortest_paths(self, include_all=False):
    
        if include_all:

            visible_nodes = self.return_visible_nodes(include_all=include_all)

            return {source: {target: nx.shortest_path(self, source, target) for target in visible_nodes if source != target} for source in visible_nodes}

        else:

            visible_nodes = self.return_visible_nodes(include_all=include_all)

            subgraph = nx.Graph()

            subgraph.add_nodes_from(visible_nodes)

            subgraph.add_edges_from(self.return_visible_edges())

            return {source: {target: nx.shortest_path(subgraph, source, target) for target in visible_nodes if source != target} for source in visible_nodes}


    def get_shortest_path(self, source, target, include_all=False):

        if include_all:

            return nx.shortest_path(self, source, target)
        
        subgraph = nx.Graph()

        visible_nodes = self.return_visible_nodes()

        subgraph.add_nodes_from(visible_nodes)

        subgraph.add_edges_from(self.return_visible_edges())

        return nx.shortest_path(subgraph, source, target)
                    



                

                       
            
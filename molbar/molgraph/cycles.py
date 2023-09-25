import networkx as nx
import numpy as np

class Cycle:

    def detect_cycles(self, include_all=False) -> None:
        """
        Detects cycles in the molecule and adds them to the nodes and edges.

        Args:
            include_all (bool, optional): If all nodes and not only the visible no  des should be considered. The default value is False.

        Returns: 
            None
        """

        if include_all: 

            cycle_basis = nx.minimum_cycle_basis(self)

        else:

            self.set_nodes_visible(attributes="is_metal", values=False)

            visible_nodes = self.return_visible_nodes()

            cycle_basis = nx.minimum_cycle_basis(self.subgraph(visible_nodes))

        cycles = [cycle for cycle in cycle_basis if len(cycle) < 12]

        if not include_all:

            cycles = self._add_metal_cycles(cycles)

        self._add_cycles_to_nodes(cycles)

        self._add_cycles_to_edges()

        self._add_smallest_cycle_size_to_nodes(cycles)

    def _add_cycles_to_nodes(self, cycles: list) -> None:
        """
        Adds the cycles to the nodes data structure as cycle_ids.

        Args:
            cycles (list): list of cycles

        Returns:
            None
        """

        for i, cycle in enumerate(cycles):

            for node in cycle:

                if "cycle_id" in self.nodes[node]:

                    self.nodes[node]["cycle_id"].append(i)

                else:

                    self.add_node(node, cycle_id=[i])

    def _add_metal_cycles(self, cycles: list) -> None:
        """

        Detects additonal metal cycles.
        Metal cycles are cycles in the graph that contains one metal node and one node that has not been part of a cycle before.

        Args:
            cycles (list): list of cycles

        Returns:
            cycles(list): updated list of cycles
        """

        self.set_nodes_visible(include_all=True)

        visible_nodes = self.return_visible_nodes()

        metal_nodes = self.return_nodes(attributes="is_metal", values=True)

        if len(metal_nodes) != 0:

            visible_nodes += metal_nodes

            self.set_nodes_visible(visible_nodes=visible_nodes)

            metal_cycle_basis = nx.minimum_cycle_basis(self.subgraph(visible_nodes))

            metal_cycles = [cycle for cycle in metal_cycle_basis if (len(cycle) < 12) and (len(cycle) > 3 )and  any([metal_node in cycle for metal_node in metal_nodes])]

            for cycle in metal_cycles:

                visible_nodes = [node for node in cycle if node not in metal_nodes] 

                self.set_nodes_visible(visible_nodes=visible_nodes)

                if any(data is None for data in self.return_node_data(attribute="cycle_id")):

                    cycles.append(cycle)

        return cycles

    def _add_cycles_to_edges(self) -> None:
        """
        Adds the cycles to the edges data structure as cycle_ids.

        Returns:
            None
        """

        for edge in self.edges():

            self.set_nodes_visible(visible_nodes=edge)

            cycle_ids = self.return_node_data("cycle_id")

            if (cycle_ids[0] is not None) and (cycle_ids[1] is not None):

                intersection = set(cycle_ids[0]).intersection(set(cycle_ids[1]))

                if intersection:

                    self.add_edge(edge[0], edge[1], cycle_id=list(intersection))

    def _add_smallest_cycle_size_to_nodes(self, cycles: list) -> None:
        """
        Adds the size of the smallest cycle a node is part of to the nodes data structure as smallest_cycle_size attribute.

        Args:
            cycles (list): list cycles

        Returns:
            None
        """
        
        cycle_nodes = set(node for cycle in cycles for node in cycle)

        minimal_cycle_sizes = {}

        for node in cycle_nodes:

            min_size = np.inf

            for cycle in cycles:

                if len(cycle) < min_size:

                    min_size = len(cycle)

            minimal_cycle_sizes[node] = min_size
            
        self.set_nodes_visible(visible_nodes=cycle_nodes)

        visible_nodes = self.return_visible_nodes()

        minimal_cycle_sizes = [minimal_cycle_sizes[node] for node in visible_nodes]

        self.add_node_data(attribute="smallest_cycle_size", new_data=minimal_cycle_sizes)
import networkx as nx
from collections import defaultdict
import numpy as np

class Cycle:

    def __init__(self):

        pass

    def detect_cycles(self, include_all=False):

        if include_all: 

            cycle_basis = nx.cycle_basis(self)

            cycles = self.refine_cycle_basis(cycle_basis)

        else:

            self.set_nodes_visible(attributes="is_metal", values=False)

            visible_nodes = self.return_visible_nodes()

            cycle_basis = nx.cycle_basis(self.subgraph(visible_nodes))

            cycles = self.refine_cycle_basis(cycle_basis)

        for i, cycle in enumerate(cycles):

            for node in cycle:

                if "cycle_id" in self.nodes[node]:

                    self.nodes[node]["cycle_id"].append(i)

                else:

                    self.add_node(node, cycle_id=[i])
        
        if not include_all:

            self.set_nodes_visible(include_all=True)

            metal_nodes = self.return_nodes(attributes="is_metal", values=True)

            if len(metal_nodes) == 0:

                self.add_edges_to_cycles()

                self.add_smallest_cycle_size_to_nodes()

                return

            visible_nodes += metal_nodes

            self.set_nodes_visible(visible_nodes=visible_nodes)

            metal_cycle_basis = nx.cycle_basis(self.subgraph(visible_nodes))

            metal_cycles = self.refine_cycle_basis(metal_cycle_basis)

            cycle_id = len(cycles)

            if cycle_id > 0:

                cycle_id += 1

            for cycle in metal_cycles:

                visible_nodes = [node for node in cycle if node not in metal_nodes] 

                self.set_nodes_visible(visible_nodes=visible_nodes)

                if any(data is None for data in self.return_node_data(attribute="cycle_id")):

                    for node in cycle:

                        if "cycle_id" in self.nodes[node]:

                            self.nodes[node]["cycle_id"].append(cycle_id)

                        else:

                            self.add_node(node, cycle_id=[cycle_id])

                cycle_id += 1

        self.add_edges_to_cycles()

        self.add_smallest_cycle_size_to_nodes()
        
    def add_edges_to_cycles(self):

        for edge in self.edges():

            self.set_nodes_visible(visible_nodes=edge)

            cycle_ids = self.return_node_data("cycle_id")

            if (cycle_ids[0] is not None) and (cycle_ids[1] is not None):

                intersection = set(cycle_ids[0]).intersection(set(cycle_ids[1]))

                if intersection:

                    self.add_edge(edge[0], edge[1], cycle_id=list(intersection))

    def add_smallest_cycle_size_to_nodes(self):

        self.set_nodes_visible(visible_nodes=self.minimal_cycle_sizes.keys())

        visible_nodes = self.return_visible_nodes()

        minimal_cycle_sizes = [self.minimal_cycle_sizes[node] for node in visible_nodes]

        self.add_node_data(attribute="smallest_cycle_size", new_data=minimal_cycle_sizes)


    def refine_cycle_basis(self, cycles):

        cycle_nodes = set(node for cycle in cycles for node in cycle)

        self.minimal_cycle_sizes = self.get_minimal_cycle_sizes(cycles)

        self.set_nodes_visible(visible_nodes=cycle_nodes)

        cycles = [cycle for starting_node in cycle_nodes for cycle in self.find_cycles_from_node(starting_node)]

        return set([tuple(sorted(cycle)) for cycle in cycles])

    def find_cycles_from_node(self, starting_node):

        smaller_cycles = set()

        start_adjacent_nodes = self.return_adjacent_nodes([starting_node], is_adjacent_visible=True)

        queue = set(tuple([starting_node, adjacent_atom]) for adjacent_atom in start_adjacent_nodes)

        while queue:

            current_cycle = list(queue.pop())

            latest_node = current_cycle[-1]

            for adjacent_node in self.return_adjacent_nodes([latest_node], is_adjacent_visible=True):

                if (adjacent_node == starting_node) & (len(current_cycle) > 2):

                    for new_cycle_node in current_cycle:

                        if self.minimal_cycle_sizes[new_cycle_node] > len(current_cycle):

                            self.minimal_cycle_sizes[new_cycle_node] = len(current_cycle)

                    if tuple(sorted(current_cycle)) not in [tuple(sorted(ring)) for ring in smaller_cycles]:

                        smaller_cycles.add(tuple(current_cycle))
                
                # If the adjacent atom is already part of the current ring, skip it
                elif adjacent_node in current_cycle:

                    continue
                
                # If the ring size exceeds 8 atoms, skip it. And if the ring size is larger than the smallest ring size of the startung atom, skip it. (we want the smallest ring)
                elif (len(current_cycle) > self.minimal_cycle_sizes[starting_node]) | (len(current_cycle) > 8):

                    continue

                else:
                    # Expand the current ring with the adjacent atom and add it to the queue
                    expanded_ring = current_cycle + [adjacent_node]

                    if tuple(sorted(expanded_ring)) not in [tuple(sorted(ring)) for ring in smaller_cycles]:

                        queue.add(tuple(expanded_ring))

        return [cycle for cycle in smaller_cycles if (len(cycle) == self.minimal_cycle_sizes[starting_node])]

    
    def get_minimal_cycle_sizes(self, cycles):

        # Create a dictionary with the smallest ring size for each ring atom
        minimum_ring_size_per_atom = defaultdict(lambda: float('inf'))

        # Loop over all rings in the cycle basis
        for cycle in cycles:
            # Loop over all atoms in the ring
            for atom in cycle:
                # Update the smallest ring size for each atom in the ring, if the current ring is smaller than the stored smallest ring size
                minimum_ring_size_per_atom[atom] = min(len(cycle), minimum_ring_size_per_atom[atom])
        # Return the dictionary
        return dict(minimum_ring_size_per_atom)
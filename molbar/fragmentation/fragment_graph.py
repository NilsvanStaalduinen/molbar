import networkx as nx


class FragmentGraph:

    def merge_fragments(self):
        """
        Merges connected fragments in the graph and updates self.fragment_indices with the merged fragments.
        """
        fragment_graph = self.prepare_fragment_graph()

        connected_components = nx.connected_components(fragment_graph)

        merged_fragment_indices = []

        for connected_fragments in connected_components:

            # Get all core atoms from connected fragments
            merged_core_atoms = list(set([atomic_id for id in connected_fragments for atomic_id in self.fragment_indices[id]]))

            merged_fragment_indices.append(merged_core_atoms)

        # Sort merged fragments by length (number of core atoms) in decreasing order
        merged_fragment_indices.sort(key=len, reverse=True)

        self.fragment_indices = merged_fragment_indices

    def prepare_fragment_graph(self) -> nx.Graph:
        """
        Creates a graph where nodes represent fragments and edges represent intersections between fragments.

        Returns:
            A networkx Graph object representing the fragment graph.
        """
        num_fragments = len(self.fragment_indices)

        # Create a list of all pairs of fragment indices
        fragment_pairs = [(i, j) for i in range(num_fragments) for j in range(i + 1, num_fragments)]

        # Filter pairs that share at least one core atom
        edges = [(i, j) for (i, j) in fragment_pairs if set(self.fragment_indices[i]).intersection(self.fragment_indices[j])]
        
        # Create a graph from the edges and fragments list using the nx.Graph constructor

        fragments = list(range(len(self.fragment_indices)))

        fragment_graph = nx.Graph(nodes=fragments, edges=edges)

        fragment_graph.add_nodes_from(fragments)

        fragment_graph.add_edges_from(edges)

        return fragment_graph

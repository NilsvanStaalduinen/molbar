import networkx as nx

class FragmentGraph:

    def __init__(self) -> None:
        
        self.merge_fragments()


    def merge_fragments(self):

        fragment_graph = self.prepare_fragment_graph()

        connected_components = nx.connected_components(fragment_graph)

        merged_fragment_indices = []

        for connected_fragments in connected_components:

            merged_core_atoms = list(set([atomic_id for id in connected_fragments for atomic_id in self.fragment_indices[id]]))

            merged_fragment_indices.append(merged_core_atoms)

        merged_fragment_indices.sort(key=len, reverse=True)

        self.fragment_indices = merged_fragment_indices

    def prepare_fragment_graph(self) -> nx.Graph:

        graph = nx.Graph()

        fragments = list(range(len(self.fragment_indices)))

        graph.add_nodes_from(fragments)

        edges = []

        for i in fragments:

            for j in fragments:

                if j > i:

                    ith_fragment = self.fragment_indices[i]

                    jth_fragment = self.fragment_indices[j]

                    intersection = list(
                        set(ith_fragment).intersection(jth_fragment))

                    if len(intersection) >= 1:

                        edges.append([i, j])

        graph.add_edges_from(edges)

        return graph



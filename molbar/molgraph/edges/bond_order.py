import numpy as np
import itertools
import molbar.molgraph.edges.bo_matrix as bo

class BondOrder:

    def __init__(self) -> None:
        pass

    def assign_bond_orders(self):
        """
        Adds bond orders as edge weights to the graph.

        Returns:
            None
        """

        self.set_nodes_visible(attributes="is_metal", values=False)

        visible_nodes = self.return_visible_nodes()

        degree = self.get_degree()

        valences = self.return_node_data(attribute="atomic_valences")

        is_unsaturated = [True if (node_data[1].get("visible") == True) and (degree[i] < valences[i][0]) else False for i, node_data in enumerate(self.return_visible_nodes(data=True))]

        self.add_node_data(attribute="possible_unsaturated", new_data=is_unsaturated)

        self.set_nodes_visible(attributes=["possible_unsaturated", "is_metal"], values=[True, False])

        unsaturated_fragments = self.connected_components()

        for core_nodes in unsaturated_fragments:
           
            if len(core_nodes) > 1:

                self.get_bond_order_for_fragment(core_nodes, visible_nodes)
                
    def get_bond_order_for_fragment(self, core_nodes, visible_nodes):

        self.set_nodes_visible(visible_nodes=visible_nodes)

        adjacent_nodes = self.return_adjacent_nodes(core_nodes)

        self.set_nodes_visible(visible_nodes=core_nodes+adjacent_nodes)

        n_atoms = self.return_n_atoms()

        visible_nodes = self.return_visible_nodes()

        are_core = [1 if node in core_nodes else 0 for node in visible_nodes]

        atomic_valences = self.return_node_data(attribute="atomic_valences")

        degrees = self.get_degree()

        atomic_valences = [list(valence) if is_core == 1 else [degree] for valence, degree, is_core in zip(atomic_valences, degrees, are_core)]

        atomic_numbers = self.return_node_data(attribute="atomic_numbers")

        elements = self.return_node_data(attribute="elements")

        all_valence_combinations = self.get_combinations_of_valences(elements, atomic_valences, degrees, are_core)

        cn_matrix = self.return_cn_matrix()

        fragment_bo_matrix = bo.bond_order_detection.get_best_bo_matrix(n_atoms, cn_matrix, degrees, atomic_numbers, all_valence_combinations, are_core)

        for i in range(n_atoms):

            for j in range(n_atoms):

                if (j > i) and (fragment_bo_matrix[i,j] > 1):

                    self.add_edge(visible_nodes[i], visible_nodes[j], bo=fragment_bo_matrix[i,j])

    def get_combinations_of_valences(self, atoms, atomic_valences: list, degrees: list, are_core: list) -> list:
        """
        Checks for each which valences are possible (valence must be greater than actual coordination number) and creates itertools.product
        representing all atomic valence combinations.

        Returns:
            itertools.product: all atomic valence combinations
        """
        all_possible_valences = []

        for n, is_core in enumerate(are_core):
            
            if is_core == True:

                atom = atoms[n]

                degree = degrees[n]
                # For each atom, gets all possible valences
                
                possible_valences = atomic_valences[n]

                if (atom == "S"):
                    
                    if (degree <= 2):
                    
                        possible_valence_for_atom = [2]
                    
                    elif (degree == 3):

                        possible_valence_for_atom = [4]

                    elif ((degree == 4) | (degree == 5) | (degree == 6)):

                        possible_valence_for_atom = [6]

                    else:
                            
                        possible_valence_for_atom = [degree]

                elif (atom == "P"):

                    if degree <= 3:

                        possible_valence_for_atom = [3]

                    else:

                        possible_valence_for_atom = [5]

                # If atom has no valence of 0 and coordination number is less than maximum possible valence, then all select all possible valences.
                elif (0 not in possible_valences) & (degree <= max(possible_valences)):

                    possible_valence_for_atom = [
                        valence for valence in atomic_valences[n] if valence >= degree]
                else:
                    # If atom has valence of 0 or coordination number is greater than maximum possible valence, then only select coordination number as possible valence.
                    # This refers to being only singly bonded.
                    possible_valence_for_atom = [degree]

                all_possible_valences.append(possible_valence_for_atom)

            else:

                # For each adjacent atom, aka saturated atom, only select coordination number as possible valence 
                # (we cut the graph, and its coordination number is only one while already beeing saturated)

                all_possible_valences.append([degrees[n]])
        

        # Creates itertools.product of all possible valences
        return np.asfortranarray([list for list in itertools.product(*all_possible_valences)]).T






            






       

import numpy as np
from molbar.helper.vector import Vector

class Dihedral:


    def __init__(self) -> None:
        
        pass

    def add_db_dihedral_constraints(self):

        allowed_vsepr_classes = ["bent", "trigonal_planar", "t_shaped"]

        visible_nodes = self.return_visible_nodes()

        double_bonds = self.return_edges(attributes="bo", values=2)

        vsepr_classes = self.return_node_data(attribute="vsepr_classes", include_all=True)

        for edge in double_bonds:

            if (vsepr_classes[edge[0]] in allowed_vsepr_classes) and (vsepr_classes[edge[1]] in allowed_vsepr_classes):
                
                self._add_db_dihedral(edge)

                self.set_nodes_visible(visible_nodes=visible_nodes)

    def _add_db_dihedral(self, edge):

        ith_adjacent_nodes = [node for node in self.return_adjacent_nodes(int(edge[0]), is_adjacent_visible=True) if node not in edge]

        jth_adjacent_nodes = [node for node in self.return_adjacent_nodes(int(edge[1]), is_adjacent_visible=True) if node not in edge]

        self.set_nodes_visible(visible_nodes=list(edge)+ith_adjacent_nodes+jth_adjacent_nodes)

        coordinates = self.return_node_data(attribute="coordinates", include_all=True)

        for ith_node in ith_adjacent_nodes:

            for jth_node in jth_adjacent_nodes:

                if jth_node > ith_node:

                    dihedral = [ith_node, edge[0], edge[1], jth_node]

                else:

                    dihedral = [jth_node, edge[1], edge[0], ith_node]

                self._add_single_db_dihedral(dihedral, coordinates)

                self.set_nodes_visible(visible_nodes=list(edge)+ith_adjacent_nodes+jth_adjacent_nodes)

    def _add_single_db_dihedral(self, dihedral, coordinates):

        real_dihedral = Vector(coordinates[dihedral]).calculate_dihedral()

        deviations = {-180.0: np.abs(-180.0-real_dihedral), 0.0: np.abs(0.0-real_dihedral), 180.0: np.abs(180.0-real_dihedral)}

        ideal_dihedral = min(deviations, key=deviations.get)

        abs_deviation = np.abs(ideal_dihedral-real_dihedral)

        edge_constraints = self.get_edge_data(dihedral[1], dihedral[2], default=None).get("dihedral_constraints")

        if dihedral[1] < dihedral[2]:

            new_constraint = {"nodes": [dihedral[0], dihedral[3]], "dihedral": ideal_dihedral*np.pi/180.}
        
        else:

            new_constraint = {"nodes": [dihedral[3], dihedral[0]], "dihedral": ideal_dihedral*np.pi/180.}
    
        if abs_deviation > 20.0:

            self.add_edge(dihedral[1], dihedral[2], bo=1)
                          
            return 

        if edge_constraints is None:

            self.add_edge(dihedral[1], dihedral[2], dihedral_constraints = [new_constraint])

            self.set_nodes_visible(visible_nodes=[dihedral[1], dihedral[2]])

            self.add_node_data(attribute="in_accepted_db", new_data=[True]*2)

        else:

            edge_constraints.append(new_constraint)

            self.add_edge(dihedral[1], dihedral[2], dihedral_constraints = edge_constraints)


    def add_cycle_dihedral_constraints(self):

        all_cycle_ids = self.return_edge_data(attribute="cycle_id", nodes_visible=True, include_all=False)

        edges = self.return_visible_edges(nodes_visible=True)

        cycles = list(set([cycle_id for cycle_ids in all_cycle_ids if cycle_ids is not None for cycle_id in cycle_ids]))

        edges_in_cycles = [[edge for i, edge in enumerate(edges) if (all_cycle_ids[i] is not None) and (cycle in all_cycle_ids[i])] for cycle in cycles ]

        nodes_in_cycle = [set([node for edge in edges_in_cycle for node in edge]) for edges_in_cycle in edges_in_cycles]

        for edges_in_cycle, cycle_nodes in zip(edges_in_cycles, nodes_in_cycle):

            self._add_cycle_dihedral(edges_in_cycle, cycle_nodes)


    def  _add_cycle_dihedral(self, edges_in_cycle, nodes_in_cycle):
            
        self.set_nodes_visible(visible_nodes=list(nodes_in_cycle))

        self.set_edges_visible(visible_edges=edges_in_cycle[1:])

        starting_edge = edges_in_cycle[0]

        shortest_path = self.get_shortest_path(starting_edge[0], starting_edge[1])
        
        for _ in range((len(nodes_in_cycle))):

            shortest_path = shortest_path[1:] + [shortest_path[0]]

            if len(nodes_in_cycle) == 3:

                adjusted_shortest_path = shortest_path + [shortest_path[0]]

                self._add_single_cycle_dihedral(adjusted_shortest_path)

            else:

                self._add_single_cycle_dihedral(shortest_path)


    def _add_single_cycle_dihedral(self, shortest_path):

        first_cycles = self.get_edge_data(shortest_path[0], shortest_path[1], default=None).get("cycle_id")

        second_cycles = self.get_edge_data(shortest_path[2], shortest_path[3], default=None).get("cycle_id")

        if len(first_cycles) == len(second_cycles):

            if set(first_cycles) != set(second_cycles):

                return
        else:

            return
        
        if self.get_edge_data(shortest_path[1], shortest_path[2], default=None).get("bo") > 1:

            self.set_nodes_visible(visible_nodes=[shortest_path[1], shortest_path[2]])

            if all(self.return_node_data(attribute="in_accepted_db", include_all=True)):

                return

        edge_constraints = self.get_edge_data(shortest_path[1], shortest_path[2], default=None).get("dihedral_constraints")

        if shortest_path[1] > shortest_path[2]:

            new_constraint = {"nodes": [shortest_path[3], shortest_path[0]], "dihedral": 0.0}

        else:

            new_constraint = {"nodes": [shortest_path[0], shortest_path[3]], "dihedral": 0.0}

        if edge_constraints is None:

            self.add_edge(shortest_path[1], shortest_path[2], dihedral_constraints = [new_constraint])

        else:

            edge_constraints.append(new_constraint)

            self.add_edge(shortest_path[1], shortest_path[2], dihedral_constraints = edge_constraints)
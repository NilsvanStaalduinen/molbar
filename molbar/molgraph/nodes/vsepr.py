import os 
import json
import numpy as np
from ase import Atoms
from molbar.io.filereader import FileReader
from dscribe.descriptors import SOAP
from molbar.helper.vector import Vector
from scipy.spatial.transform import Rotation 
from itertools import permutations

class VSEPR:

    def classify_nodes_geometry(self, is_adjacent_visible=False, include_all=False) -> None:
        """
        Classifies the geometry of all nodes of the molecule according to VSEPR theory.

        Args:
            is_adjacent_visible (bool, optional): Whether to consider only visible adjacent nodes for the classification. Defaults to False.
            include_all (bool, optional): Whether to classify all nodes in the classification. Otherwise only visible nodes are classified. Defaults to False.
        
        Returns:
            None
        """

        if self.is_2D:

            self.classify_nodes_geometry_from2D()

            return

        # Load ideal SOAPs from file
        with open(os.path.join(os.path.dirname(__file__), "..", "..", "data", 'soap.json')) as json_file:

            self.ideal_soaps = json.load(json_file)

        if include_all:

            nodes = [node for node, data in self.nodes(data=True)]

        else:

            nodes = [node for node, data in self.nodes(data=True) if data.get("visible") == True]

        # Classify all nodes
        vsepr_classes = [self._classify_node_geometry(node, nodes, is_adjacent_visible=is_adjacent_visible)  for node in nodes]
        
        # Add classification to nodes
        self.add_node_data(attribute="vsepr_classes", new_data=vsepr_classes)

        del self.ideal_soaps

    def _classify_node_geometry(self, central_node: int, initial_visible_nodes: list, is_adjacent_visible=False) -> str:
        """
        Classifies the geometry of one node of the molecule according to VSEPR theory.

        Args:
            node (int): node id
            nodes (list): list of all visible nodes
            is_adjacent_visible (bool, optional): Whether to consider only visible adjacent nodes for the classification. Defaults to False.

        Returns:
            str: VSEPR class of the node.
        """

        # Get adjacent nodes to central node
        adjacent_nodes = self.return_adjacent_nodes(central_node, is_adjacent_visible=is_adjacent_visible)

        self.set_nodes_visible(visible_nodes=[central_node])

        # Check if node is in cycle, has influence on VSEPR class, e.g. usally only linear geometry is allowed, but is allowed to be bent if in cycle
        if self.return_node_data(attribute="cycle_id")[0] is not None: 
            
            is_in_cycle = True

        else:

            is_in_cycle = False

        self.set_nodes_visible(visible_nodes=[central_node]+adjacent_nodes)

        visible_nodes = self.return_visible_nodes()
        # Get index of central node in visible nodes
        core_index = visible_nodes.index(central_node)

        # Get coordinates of all visible nodes
        coordinates = self.return_node_data(attribute="coordinates")

        elements = self.return_node_data(attribute="elements")

        # Check if one of the adjacent nodes or central node is a metal
        is_metal = any(self.return_node_data(attribute="is_metal"))

        n_atoms = self.return_n_atoms()

        self.set_nodes_visible(visible_nodes=initial_visible_nodes)

        degrees = self.get_degree()

        in_chain = False

        for idx, node in enumerate(visible_nodes):

            if idx != core_index and elements[idx] == "C" and degrees[node] == 2:

                in_chain = True
            
        # Rescale coordinates to unit vectors, so that there is no distance dependency
        coordinates = np.array([Vector(coordinates[[core_index,i]]).unit_vector() for i in range(n_atoms)])
        
        # Calculate SOAP for central node
        soap = self._get_soap(coordinates, n_atoms, core_index)

        # Classify node according to VSEPR theory by comparing SOAP to ideal SOAPs
        vsepr_class = self._classifiy_soap(soap, elements[core_index],  n_atoms, list(elements), is_metal, is_in_cycle, in_chain)

        return vsepr_class

    def classify_nodes_geometry_from2D(self):
        visible_nodes = self.return_visible_nodes()
        elements = self.return_node_data(attribute="elements")
        degrees = self.get_degree()

        vsepr_classes = [ ]

        # for uncharged species:
        for node, element, degree in zip(visible_nodes, elements, degrees):
            self.set_nodes_visible(visible_nodes=[node])

            # Check if node is in cycle, has influence on VSEPR class, e.g. usally only linear geometry is allowed, but is allowed to be bent if in cycle
            if self.return_node_data(attribute="cycle_id")[0] is not None: 
                is_in_cycle = True

            else:
                is_in_cycle = False

            ### 0 binding partners ####

            if degree == 0:
                vsepr_classes.append("dot")
            
            ### 1 bidning partner ###

            elif degree == 1:
                vsepr_classes.append("linear_cn1")

            ### 2 binding partners ###

            # If node is in cycle, it is allowed to be bent, otherwise it is linear, bent contains no important information
            elif (degree == 2) and (is_in_cycle == False):
                vsepr_classes.append("linear_cn2")

            elif (degree == 2) and (is_in_cycle == True):
                vsepr_classes.append("bent")

            ### 3 binding partners ###

            elif (degree == 3) and (element == "P"):
                vsepr_classes.append("trigonal_pyramidal")

            elif (degree == 3) and (element != "P"):
                vsepr_classes.append("trigonal_planar")

            ### 4 binding partners ###

            elif degree == 4:
                vsepr_classes.append("tetrahedral")

            ### 5 binding partners ###

            elif degree == 5:
                vsepr_classes.append("trigonal_bipyramidal")

            ### 6 binding partners ####

            elif degree == 6:
                vsepr_classes.append("octahedral")

            ### more binding partners ####

            else:
                vsepr_classes.append("unknown")
        
        self.set_nodes_visible(visible_nodes = visible_nodes)

        self.add_node_data(attribute="vsepr_classes", new_data=vsepr_classes)


    def _classifiy_soap(self, soap: list, central_element: str, n_atoms: int, all_elements: list, adjacent_metal=False, is_in_cycle=False, in_chain=False):
        """
        Classifies the geometry of one node of the molecule according to VSEPR theory based on the SOAP of the node.

        Args:
            soap (list): SOAP of the node
            central_element (str): element of the central node
            n_adj (int): number of adjacent nodes
            adjacent_metal (bool, optional): Whether one of the adjacent nodes is a metal. Defaults to False.
            is_in_cycle (bool, optional): Whether the node is in a cycle. Defaults to False.

        Returns:
            str: VSEPR class of the node.
        """

        if n_atoms == 1:

            return "dot"

        elif n_atoms == 2:

            return "linear_cn1"
        
        ################## n_adj=3 ##################

        # If node is in cycle, it is allowed to be bent, otherwise it is linear, bent contains no important information
        elif (n_atoms == 3) and (central_element != "N") and (is_in_cycle == False):

            return "linear_cn2"
        
        elif (n_atoms == 3) and (central_element == "N") and (is_in_cycle == False) and (in_chain == False):

            return "bent"
        
        elif (n_atoms == 3) and (central_element == "N") and (is_in_cycle == False) and (in_chain == True):

            return "linear_cn2"
        
        elif (n_atoms == 3) and (is_in_cycle == True):

            return "bent"
        
        ################## n_adj=4 ##################

        # If element is not C, N or O, it is allowed to be trigonal planar, trigonal pyramidal or t-shaped, otherwise it assigned via hacks.
        elif (n_atoms == 4) and (central_element != "N") and (central_element != "C")  and (central_element != "O"):

            return self._get_best_fit(soap,["trigonal_planar", "trigonal_pyramidal", "t_shaped"])

        elif (n_atoms == 4) and ((central_element == "N") or (central_element == "C")  or (central_element == "O")):

            return "trigonal_planar"
        
        ################## n_adj=5 ##################

        elif (n_atoms == 5)  and (central_element != "C" and central_element != "N" and central_element != "P"):

            return self._get_best_fit(soap, ["tetrahedral", "square_planar", "seesaw"])
        
        elif (n_atoms == 5)  and (central_element == "C") and all_elements.count("C") == 1 and all_elements.count("O") == 2 and all_elements.count("H") == 1 and (adjacent_metal == True):

            return "formate"
        
        elif (n_atoms == 5)  and (central_element == "C") and all_elements.count("C") >= 3 and (adjacent_metal == True) and (is_in_cycle == True):

            return "ferrocene"
        
        elif (n_atoms == 5):

            return "tetrahedral"
        
        ################## n_adj=6 ##################

        elif (n_atoms == 6):

            return self._get_best_fit(soap, ["trigonal_bipyramidal", "square_pyramidal"])
        
        ################## n_adj>6 ##################

        elif (n_atoms == 7):

            return "octahedral"

        elif (n_atoms == 8):

            return "pentagonal_bipyramidal_formate"
        
        elif (n_atoms == 9):

            return "square_antiprismatic"
        
        else:
            
            return "unknown"

    def _get_best_fit(self, soap, possible_classes):

        # Calculate deviations from ideal local geometries
        deviations = {key: np.linalg.norm((self.ideal_soaps[key]-soap)) for key in possible_classes}

        # Return geometry class with smallest deviation
        chosen_class =  min(deviations, key=deviations.get)
        
        return chosen_class

    def _get_soap(self, coordinates, n_atoms, core_index):
        
        elements = ["H"]*n_atoms

        elements[core_index] = "C"

        soap = SOAP(
        species=["C", "H"],
        periodic=False,
        r_cut=3.0,
        n_max=2,
        l_max=1,
        )

        ase_atoms = Atoms("".join(elements), positions=coordinates)

        return soap.create(ase_atoms, centers=[core_index])


    def constrain_nodes_angles(self, is_adjacent_visible=False, include_all=False):

        with open(os.path.join(os.path.dirname(__file__), "..", "..", "data", 'ideal_geometries.json')) as json_file:

            self.ideal_geometries = json.load(json_file)

        if include_all:

            nodes = self.nodes()

        else:

            nodes = self.return_visible_nodes()

        vsepr_classes = self.return_node_data(attribute="vsepr_classes", include_all=include_all)

        angle_data = []

        if self.constraints.get("constraints") != None:

            extra_constraints = self.constraints["constraints"].get("angles")

        else:

            extra_constraints = {}

        for node, vsepr_class in zip(nodes, vsepr_classes):

            node_angle = self._constrain_node_angle(node, nodes, vsepr_class, is_adjacent_visible=is_adjacent_visible, include_all=include_all)
   
            if extra_constraints and extra_constraints.get(node) != None:

                for extra_constraint in extra_constraints[node]:

                    node_angle += [extra_constraint]

                filtered_angles = {}

                for data_dict in node_angle:
                    nodes_key = tuple(data_dict["nodes"])
                    filtered_angles[nodes_key] = data_dict

                # Extract the filtered list of dictionaries containing the latest occurrences
                node_angle = list(filtered_angles.values())
        
            angle_data.append(node_angle)

        dihedral_data = [self._constrain_node_dihedral(node, nodes, vsepr_class, is_adjacent_visible=is_adjacent_visible, include_all=include_all) for node, vsepr_class in zip(nodes, vsepr_classes)]

        self.set_nodes_visible(visible_nodes=nodes)

        self.add_node_data(attribute="angle_constraints", new_data=angle_data)

        self.add_node_data(attribute="dihedral_constraints", new_data=dihedral_data)

        del self.ideal_geometries


    def _constrain_node_angle(self, node, nodes, vsepr_class, is_adjacent_visible=False, include_all=False):

        if vsepr_class == "unknown" or vsepr_class == "dot" or vsepr_class == "linear_cn1":

            return []
        
        if vsepr_class in ["bent", "trigonal_planar", "trigonal_pyramidal", "tetrahedral"]:
        
            return self._constrain_simple_node_angles(node, nodes, vsepr_class,  is_adjacent_visible, include_all)
        
        self.set_nodes_visible(visible_nodes=nodes)

        adjacent_atoms = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible, include_all=include_all)

        self.set_nodes_visible(visible_nodes=[node]+adjacent_atoms)

        coordinates = self.return_node_data(attribute="coordinates")

        n_atoms = self.return_n_atoms()

        visible_nodes = self.return_visible_nodes()

        core_index = visible_nodes.index(node)

        if vsepr_class not in ["bent", "linear_cn2"]:

            best_order = self._get_best_order_for_match(n_atoms, coordinates, core_index, vsepr_class)
                   
        else:

            best_order = [core_index] + [i for i in range(0, n_atoms) if i != core_index]

        ideal_angles = self.ideal_geometries[vsepr_class]["angles"]

        final_angles = []

        for ideal_angle in ideal_angles:

            angle_nodes = [ideal_angle["nodes"][0], ideal_angle["nodes"][2]]

            angle_nodes_global = [visible_nodes[best_order[node]] for node in angle_nodes]

            final_angles.append({"nodes": angle_nodes_global, "angle": ideal_angle["angle"]*np.pi/180.})

        return final_angles
    
    def _get_best_order_for_match(self, n_atoms, coordinates, core_index, vsepr_class):

        coordinates = np.array([Vector(coordinates[[core_index, i]]).unit_vector() for i in range(0, n_atoms)])

        ideal_file_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ideal_geometries", f'{vsepr_class}.xyz')

        _, ideal_coordinates, _ = FileReader(ideal_file_path).read_file()

        order = [i for i in range(0, n_atoms) if i != core_index]

        shuffled = list(permutations(order))

        rmsds = []

        for permutation in shuffled:

            coordinates_permuted = [coordinates[core_index]] + [coordinates[i] for i in permutation]

            _, rmsd = Rotation.align_vectors(coordinates_permuted, ideal_coordinates)

            rmsds.append(rmsd)

        best_order_index = np.argmin(rmsds)

        return [core_index] + list(shuffled[best_order_index])

    def _constrain_simple_node_angles(self, node, nodes, vsepr_class, is_adjacent_visible, include_all):

        self.set_nodes_visible(visible_nodes=node)

        cycle_size = self.return_node_data("smallest_cycle_size")[0]

        if (vsepr_class == "trigonal_planar") and (cycle_size == 4):

            vsepr_class = "trigonal_planar_squeezed"         
        
        cycle_ids_of_node = self.return_node_data(attribute="cycle_id")

        if cycle_ids_of_node[0] is None:

            cycles_of_node = []

        else:

            cycles_of_node = [self.cycle_nodes[idx] for idx in cycle_ids_of_node[0]]

        length_of_cycles = [len(cycle) for cycle in cycles_of_node]

        self.set_nodes_visible(visible_nodes=nodes)

        adjacent_atoms = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible, include_all=include_all)

        self.set_nodes_visible(visible_nodes=[node]+adjacent_atoms)

        coordinates = self.return_node_data(attribute="coordinates")

        n_atoms = self.return_n_atoms()

        visible_nodes = self.return_visible_nodes()

        core_index = visible_nodes.index(node)

        if vsepr_class == "tetrahedral" and len(cycles_of_node) == 2 and len(set(length_of_cycles)) == 2:

            local_angle_nodes = []

            larger_cycle_nodes = cycles_of_node[np.argmax(length_of_cycles)]

            smaller_cyle_nodes = cycles_of_node[np.argmin(length_of_cycles)]

            adjacent_nodes_in_larger_cycle = [node for node in larger_cycle_nodes if node in adjacent_atoms]

            adjacent_nodes_in_smaller_cycle = [node for node in smaller_cyle_nodes if node in adjacent_atoms]

            non_cycle_nodes = [node for node in adjacent_atoms if node not in larger_cycle_nodes and node not in smaller_cyle_nodes]

            angle_nodes_in_larger_cycle = [[visible_nodes.index(ith_node), core_index, visible_nodes.index(jth_node)] for ith_node in adjacent_nodes_in_larger_cycle if ith_node != node for jth_node in adjacent_nodes_in_larger_cycle if jth_node != node  and jth_node > ith_node]

            angle_nodes_in_smaller_cycle = [[visible_nodes.index(ith_node), core_index, visible_nodes.index(jth_node)] for ith_node in adjacent_nodes_in_smaller_cycle if ith_node != node for jth_node in adjacent_nodes_in_smaller_cycle if jth_node != node  and jth_node > ith_node]

            angle_nodes_for_non_cyclic_nodes = [[visible_nodes.index(non_cycle_node), core_index, visible_nodes.index(adjacent_node)] for non_cycle_node in non_cycle_nodes for adjacent_node in adjacent_nodes_in_larger_cycle]

            local_angle_nodes += angle_nodes_in_larger_cycle + angle_nodes_in_smaller_cycle + angle_nodes_for_non_cyclic_nodes

        else:

            local_angle_nodes = [[i, core_index, j] for i in range(n_atoms) if i != core_index for j in range(n_atoms) if j != core_index  and j > i]

        global_angle_nodes = [[visible_nodes[angle_nodes[0]],visible_nodes[angle_nodes[2]] ]for angle_nodes in local_angle_nodes]

        real_angles = [Vector(coordinates[angle]).calculate_angle() for angle in local_angle_nodes] 

        ideal_angles = list(set([angle["angle"] for angle in self.ideal_geometries[vsepr_class]["angles"]]))

        final_angles = []

        for angle_nodes, real_angle in zip(global_angle_nodes, real_angles):

            argmin_dev = np.argmin([np.abs(real_angle-ideal_angle) for ideal_angle in ideal_angles])

            final_angles.append({"nodes": angle_nodes, "angle": ideal_angles[argmin_dev]*np.pi/180.})

        return final_angles


    def _constrain_node_dihedral(self, node, nodes, vsepr_class, is_adjacent_visible=False, include_all=False):

        if vsepr_class not in ["trigonal_planar", "square_planar", "formate"]:

            return []
        
        self.set_nodes_visible(visible_nodes=nodes)

        adjacent_atoms = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible, include_all=include_all)

        self.set_nodes_visible(visible_nodes=[node]+adjacent_atoms)

        visible_nodes = self.return_visible_nodes()

        core_index = visible_nodes.index(node)

        n_atoms = self.return_n_atoms()

        coordinates = self.return_node_data(attribute="coordinates")

        dihedral_nodes = self._get_dihedral_nodes(coordinates, n_atoms, core_index)

        real_dihedrals = [Vector(coordinates[dihedral]).calculate_dihedral() for dihedral in dihedral_nodes] 

        ideal_dihedrals = [0.0, 180.0, -180.0]

        assigned_dihedrals = []

        for real_dihedral in real_dihedrals:

            deviations = []

            for ideal_dihedral in ideal_dihedrals:

                deviation = np.abs(ideal_dihedral-real_dihedral)

                if deviation < 90.0:

                    deviations.append(deviation)

                else:

                    deviations.append(np.inf)

            smallest_deviation = np.argmin(deviations)

            if deviations[smallest_deviation] != np.inf:

                assigned_dihedrals.append(ideal_dihedrals[smallest_deviation])

            else:
                    
                assigned_dihedrals.append(np.inf)

        return [{"nodes": [visible_nodes[dihedral[0]], visible_nodes[dihedral[2]], visible_nodes[dihedral[3]]], "angle": assigned_angle*np.pi/180.} for dihedral, assigned_angle in zip(dihedral_nodes, assigned_dihedrals) if assigned_angle != np.inf]
    
    
    def _get_dihedral_nodes(self, coordinates, n_atoms, core_index):
        
        dihedral_nodes =  [[i, core_index, j, k] for i in range(n_atoms) for j in range(n_atoms) for k in range(n_atoms) if len(set([i, core_index, j, k])) == len([i, core_index, j, k]) and k > i and i != core_index and j != core_index and k != core_index]

        final_dihedral_nodes = []

        for dihedral in dihedral_nodes:

            angle1 = Vector(coordinates[[dihedral[0], dihedral[1], dihedral[2]]]).calculate_angle()

            angle2 = Vector(coordinates[[dihedral[2], dihedral[1], dihedral[3]]]).calculate_angle()

            if (angle1 < 150.0 or angle1 > 210.0) and (angle2 < 150.0 or angle2 > 210.0):

                final_dihedral_nodes.append(dihedral)

        return final_dihedral_nodes
        


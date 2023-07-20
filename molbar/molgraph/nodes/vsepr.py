import os 
import json
import numpy as np
from ase import Atoms
from dscribe.descriptors import SOAP
from molbar.helper.vector import Vector

class VSEPR:

    def __init__(self) -> None:
        
        pass

    def classify_nodes_geometry(self, is_adjacent_visible=False, include_all=False):

        with open(os.path.join(os.path.dirname(__file__), "..", "..", "data", 'soap.json')) as json_file:

            self.ideal_soaps = json.load(json_file)

        if include_all:

            nodes = [node for node, data in self.nodes(data=True)]

        else:

            nodes = [node for node, data in self.nodes(data=True) if data.get("visible") == True]

        vsepr_classes = [self._classify_node_geometry(node, nodes, is_adjacent_visible=is_adjacent_visible)  for node in nodes]
        
        self.add_node_data(attribute="vsepr_classes", new_data=vsepr_classes)

        del self.ideal_soaps

    def _classify_node_geometry(self, node, nodes, is_adjacent_visible=False):

        adjacent_nodes = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible)

        self.set_nodes_visible(visible_nodes=[node])

        if self.return_node_data(attribute="cycle_id") is not None: 
            
            is_in_cycle = True

        else:

            is_in_cycle = False

        self.set_nodes_visible(visible_nodes=[node]+adjacent_nodes)

        visible_nodes = self.return_visible_nodes()

        central_index = visible_nodes.index(node)

        coordinates = self.return_node_data(attribute="coordinates")

        elements = self.return_node_data(attribute="elements")

        is_metal = any(self.return_node_data(attribute="is_metal"))

        n_atoms = self.return_n_atoms()

        coordinates = np.stack([Vector(coordinates[[i,0]]).unit_vector() if i != 0 else np.zeros(3) for i in range(n_atoms)])
        
        soap = self._get_soap(coordinates, n_atoms)

        vsepr_class = self._classifiy_soap(soap, elements[central_index], n_atoms, is_metal, is_in_cycle)

        self.set_nodes_visible(visible_nodes=nodes)

        return vsepr_class

    def _classifiy_soap(self, soap, central_element, n_atoms, adjacent_metal=False, is_in_cycle=False):

        if n_atoms == 1:

            return "dot"

        elif n_atoms == 2:

            return "linear_cn1"
        
        elif (n_atoms == 3) and (is_in_cycle == False):

            return "linear_cn2"
        
        elif (n_atoms == 3) and (is_in_cycle == True):

            return "bent"

        elif (n_atoms == 4) & (central_element != "N") & (central_element != "C"):

            return self._get_best_fit(soap,["trigonal_planar", "trigonal_pyramidal", "t_shaped"])

        elif (n_atoms == 4) & (central_element == "C") & (adjacent_metal == False):

            return "trigonal_planar"

        elif (n_atoms == 4) & (central_element == "N"):

            return "trigonal_planar"
        
        elif (n_atoms == 5)  & (central_element == "C") & (adjacent_metal == False):

            return "tetrahedral"
        
        elif (n_atoms == 5)  & (central_element == "P"):

            return "tetrahedral"
        
        elif (n_atoms == 5) & (central_element == "C" or central_element == "N") & (adjacent_metal == True):

            return self._get_best_fit(soap, ["trigonal_planar", "ferrocene"])

        elif (n_atoms == 5)  & (central_element != "C" or central_element != "N" or central_element != "P"):

            return self._get_best_fit(soap, ["tetrahedral", "square_planar", "seesaw"])

        elif (n_atoms == 6):

            return self._get_best_fit(soap, ["trigonal_bipyramidal", "square_pyramidal"])

        elif (n_atoms == 7):

            return "octahedral"

        elif (n_atoms == 8):

            return "pentagonal_bipyramidal"
        
        elif (n_atoms == 9):

            return "square_antiprismatic"
        
        else:
            
            return "unknown"

    def _get_best_fit(self, soap, possible_classes):

        # Calculate deviations from ideal local geometries
        deviations = {key: np.linalg.norm((self.ideal_soaps[key]-soap)) for key in possible_classes}

        # Return geometry class with smallest deviation
        return min(deviations, key=deviations.get)

    def _get_soap(self, coordinates, n_atoms):
        
        elements = ["C"] + ["H"]*(n_atoms-1)

        soap = SOAP(
        species=["C", "H"],
        periodic=False,
        r_cut=3.0,
        n_max=2,
        l_max=1,
        )

        ase_atoms = Atoms("".join(elements), positions=coordinates)

        return soap.create(ase_atoms, centers=[0])


    def constrain_nodes_angles(self, is_adjacent_visible=False, include_all=False):

        with open(os.path.join(os.path.dirname(__file__), "..", "..", "data", 'ideal_geometries.json')) as json_file:

            self.ideal_geometries = json.load(json_file)

        if include_all:

            nodes = self.nodes()

        else:

            nodes = self.return_visible_nodes()

        vsepr_classes = self.return_node_data(attribute="vsepr_classes", include_all=include_all)

        angle_data = [self._constrain_node_angle(node, nodes, vsepr_class, is_adjacent_visible=is_adjacent_visible, include_all=include_all) for node, vsepr_class in zip(nodes, vsepr_classes)]

        dihedral_data = [self._constrain_node_dihedral(node, nodes, vsepr_class, is_adjacent_visible=is_adjacent_visible, include_all=include_all) for node, vsepr_class in zip(nodes, vsepr_classes)]
        
        self.set_nodes_visible(visible_nodes=nodes)

        self.add_node_data(attribute="angle_constraints", new_data=angle_data)

        self.add_node_data(attribute="dihedral_constraints", new_data=dihedral_data)

        del self.ideal_geometries


    def _constrain_node_angle(self, node, nodes, vsepr_class, is_adjacent_visible=False, include_all=False):

        if vsepr_class == "unknown":

            return []
        
        if vsepr_class == "pentagonal_bipyramidal":

            return []
        
        self.set_nodes_visible(visible_nodes=nodes)

        adjacent_atoms = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible, include_all=include_all)

        self.set_nodes_visible(visible_nodes=[node]+adjacent_atoms)

        coordinates = self.return_node_data(attribute="coordinates")

        n_atoms = self.return_n_atoms()

        visible_nodes = self.return_visible_nodes()

        core_index = visible_nodes.index(node)

        if n_atoms <= 2:

            return []
        
        angle_nodes =  [[i, core_index, j] for i in range(n_atoms) for j in range(n_atoms) if i > j and i != core_index and j != core_index]

        real_angles = [Vector(coordinates[angle]).calculate_angle() for angle in angle_nodes] 

        ideal_angles = self.ideal_geometries[vsepr_class]["angles"]

        assigned_angles = [ideal_angles[np.argmin([np.abs(ideal_angle-real_angle) for ideal_angle in ideal_angles])] for real_angle in real_angles]

        return [{"nodes": [visible_nodes[angle[0]], visible_nodes[angle[2]]], "angle": assigned_angle*np.pi/180.} for angle, assigned_angle in zip(angle_nodes, assigned_angles)]



    def _constrain_node_dihedral(self, node, nodes, vsepr_class, is_adjacent_visible=False, include_all=False):

        if vsepr_class == "unknown":

            return []
        
        if vsepr_class == "square_pyramidal":

            return []
        
        if vsepr_class == "pentagonal_bipyramidal":

            return []
        
        self.set_nodes_visible(visible_nodes=nodes)

        adjacent_atoms = self.return_adjacent_nodes(node, is_adjacent_visible=is_adjacent_visible, include_all=include_all)

        self.set_nodes_visible(visible_nodes=[node]+adjacent_atoms)

        coordinates = self.return_node_data(attribute="coordinates")

        n_atoms = self.return_n_atoms()

        visible_nodes = self.return_visible_nodes()

        core_index = visible_nodes.index(node)

        if n_atoms <= 3:

            return []
        
        dihedral_nodes = self._get_dihedral_nodes(coordinates, n_atoms, core_index)

        real_dihedrals = [Vector(coordinates[dihedral]).calculate_dihedral() for dihedral in dihedral_nodes] 

        ideal_dihedrals = self.ideal_geometries[vsepr_class]["dihedrals"]

        assigned_dihedrals = [ideal_dihedrals[np.argmin([np.abs(ideal_dihedral-real_dihedral) for ideal_dihedral in ideal_dihedrals])] for real_dihedral in real_dihedrals]

        return [{"nodes": [visible_nodes[dihedral[0]], visible_nodes[dihedral[2]], visible_nodes[dihedral[3]]], "angle": assigned_angle*np.pi/180.} for dihedral, assigned_angle in zip(dihedral_nodes, assigned_dihedrals)]
    
    
    def _get_dihedral_nodes(self, coordinates, n_atoms, core_index):
        
        dihedral_nodes =  [[i, core_index, j, k] for i in range(n_atoms) for j in range(n_atoms) for k in range(n_atoms) if len(set([i, core_index, j, k])) == len([i, core_index, j, k]) and k > i and i != core_index and j != core_index and k != core_index]

        final_dihedral_nodes = []

        for dihedral in dihedral_nodes:

            angle1 = Vector(coordinates[[dihedral[0], dihedral[1], dihedral[2]]]).calculate_angle()

            angle2 = Vector(coordinates[[dihedral[1], dihedral[2], dihedral[3]]]).calculate_angle()

            if (angle1 < 160.0 or angle1 > 200.0) and (angle2 < 160.0 or angle2 > 200.0):

                final_dihedral_nodes.append(dihedral)

        return final_dihedral_nodes
        

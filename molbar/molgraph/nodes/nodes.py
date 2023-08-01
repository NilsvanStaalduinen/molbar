
import os
import json
import numpy as np
from collections.abc import Iterable
from scipy.spatial.distance import cdist

class Nodes:

    def __init__(self):

        pass

    def load_data(self):

        with open(os.path.join(os.path.dirname(__file__), "..", "..","data", 'element_data.json')) as json_file:

            data = json.load(json_file)

        return data
    
    def return_nodes(self, attributes=None, values=None, include_all=False):

        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        elif (isinstance(attributes, Iterable) and isinstance(values, Iterable)) and (isinstance(attributes, str) == False and isinstance(values, str) == False):

            assert len(attributes) == len(values), "attributes and values must have the same length"

        elif not include_all:

            raise ValueError("You must provide either (attributes and values) as str (one attribute) or as lists/np.array (several attributes) or visible_nodes as a list.")

        if include_all:

            return self.nodes

        else:

            return [node for node, data in self.nodes(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)]) and (data.get("visible") == True)]
    
    def return_node_data(self, attribute, include_all=False):

        if include_all:

            data = [data.get(attribute) for node, data in self.nodes(data=True)]
        
        else:

            data = [data.get(attribute) for node, data in self.nodes(data=True) if data.get("visible") == True]
        
        try:

            return np.array(data)

        except ValueError:

            return data 
    
    def add_node_data(self, attribute, new_data):

        visible_nodes = [(node, data) for node, data in self.nodes(data=True) if data.get("visible") == True]

        assert len(visible_nodes) == len(new_data), "new data must have the same length as the number of visible nodes"
        
        for node_data, new_data_point in zip(visible_nodes, new_data):

            if node_data[1].get("visible") == True:

                node_data[1][attribute] = new_data_point

                self.add_node(node_data[0], **node_data[1])
    
    def get_data_for_element(self, element):

        atomic_number = self.element_data["atomic_numbers"].get(element)

        rcov = self.element_data["rcov"][atomic_number-1]

        en_pauling =self.element_data["en_pauling"][atomic_number-1]

        cn_fak = self.element_data["cn_fak"][atomic_number-1]

        per_fak = self.element_data["per_fak"][atomic_number-1]

        masses = self.element_data["masses"][atomic_number-1]

        is_metal = self.element_data["is_metal"][atomic_number-1]

        valences = self.element_data["atomic_valences"][atomic_number-1]

        return {"atomic_numbers": atomic_number, "rcov":rcov, "en_pauling":en_pauling, "cn_fak":cn_fak, "per_fak":per_fak, "masses":masses, "is_metal": is_metal, "atomic_valences": valences}

    def return_distance_matrix(self, include_all=False):

        if include_all:
            return cdist(self.return_node_data(attribute="coordinates", include_all=True), self.return_node_data(attribute="coordinates", include_all=True))
        
        return cdist(self.return_node_data(attribute="coordinates"), self.return_node_data(attribute="coordinates"))
    
    def set_nodes_visible(self, attributes=None, values=None, visible_nodes=None, include_all=False):

        if isinstance(attributes, str):

            attributes = [attributes]

            values = [values]

        elif (isinstance(attributes, Iterable) and isinstance(values, Iterable)) and (isinstance(attributes, str) == False and isinstance(values, str) == False):

            assert len(attributes) == len(values), "attributes and values must have the same length"

        elif isinstance(visible_nodes, Iterable) and isinstance(visible_nodes, str) == False:

            pass

        elif isinstance(visible_nodes, int):

            visible_nodes = [visible_nodes]

        elif not include_all:

            raise ValueError("You must provide either (attributes and values) as str (one attribute) or as lists/np.array (several attributes) or visible_nodes as a list.")

        if include_all:
            self.add_nodes_from(self.nodes,visible=True)
            return

        self.add_nodes_from(self.nodes,visible=False)

        if visible_nodes is not None:

            self.add_nodes_from(visible_nodes, visible=True)

        elif attributes and values:

            visible_nodes = [node for node, data in self.nodes(data=True) if all([data.get(attribute) == value for attribute, value in zip(attributes, values)])] 

            self.add_nodes_from(visible_nodes, visible=True)

        else:

            raise ValueError("Either (attribute and value) or visible_nodes must be provided.")
        
    def set_nodes_unvisible(self, attribute="", value="", include_all=False):

        if include_all:
            self.add_nodes_from(self.nodes,visible=False)
            return
        
        self.add_nodes_from(self.nodes,visible=True)

        unvisible_nodes = [node for node, data in self.nodes(data=True) if data[attribute] == value]

        self.add_nodes_from(unvisible_nodes, visible=False)


    def return_adjacent_nodes(self, core_nodes, include_all=False, is_adjacent_visible=True):

        if isinstance(core_nodes, int) or isinstance(core_nodes, np.int64):

            core_nodes = [core_nodes]

        if include_all:

            adjacent_nodes = [self.neighbors(node) for node in self.nodes()]

        else:

            nodes_data = self.nodes(data=True)

            if is_adjacent_visible:

                adjacent_nodes = [adjacent_node for core_node in core_nodes if nodes_data[core_node].get("visible") == True for adjacent_node in self.neighbors(core_node) if (nodes_data[adjacent_node].get("visible") == True) and (adjacent_node not in core_nodes)]
            
            else:

                adjacent_nodes = [adjacent_node for core_node in core_nodes if nodes_data[core_node].get("visible") == True for adjacent_node in self.neighbors(core_node) if (adjacent_node not in core_nodes)]
            
        return list(set(adjacent_nodes))
        
    def return_visible_nodes(self, data=False, include_all=False):

        if include_all:

            return self.nodes(data=data)
        
        else:

            if data == True:
                    
                    return [(node, data) for node, data in self.nodes(data=True) if data.get("visible") == True]
            else:

                    return [node for node, data in self.nodes(data=True) if data.get("visible") == True]
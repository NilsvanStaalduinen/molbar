
import numpy as np
import networkx as nx

atomic_valences = {'H': [0], 'D': [0], 'He': [0],
                   'Li': [0], 'Be': [0], 'B': [3, 4], 'C': [4], 'N': [3, 4], 'O': [2, 1], 'F': [1], 'Ne': [0],
                   'Na': [0], 'Mg': [0], 'Al': [3, 4], 'Si': [4], 'P': [5, 3], 'S': [6, 3, 2], 'Cl': [0], 'Ar': [0],
                   'K': [0], 'Ca': [0], 'Sc': [0], 'Ti': [0], 'V': [0], 'Cr': [0], 'Mn': [0], 'Fe': [0], 'Co': [0], 'Ni': [0], 'Cu': [0], 'Zn': [0], 'Ga': [0], 'Ge': [0], 'As': [0], 'Se': [0], 'Br': [0], 'Kr': [0],
                   'Rb': [0], 'Sr': [0], 'Y': [0], 'Zr': [0], 'Nb': [0], 'Mo': [0], 'Tc': [0], 'Ru': [0], 'Rh': [0], 'Pd': [0], 'Ag': [0], 'Cd': [0], 'In': [0], 'Sn': [0], 'Sb': [0], 'Te': [0], 'I':  [0], 'Xe': [0],
                   'Cs': [0], 'Ba': [0],
                   'La': [0], 'Ce': [0], 'Pr': [0], 'Nd': [0], 'Pm': [0], 'Sm': [0], 'Eu': [0], 'Gd': [0], 'Tb': [0], 'Dy': [0], 'Ho': [0], 'Er': [0], 'Tm': [0], 'Yb': [0], 'Lu': [0],
                   'Hf': [0], 'Ta': [0], 'W': [0], 'Re': [0], 'Os': [0], 'Ir': [0], 'Pt': [0], 'Au': [0], 'Hg': [0], 'Tl': [0], 'Pb': [0], 'Bi': [0], 'Po': [0], 'At': [0], 'Rn': [0],
                   'Fr': [0], 'Ra': [0],
                   'Ac': [0], 'Th': [0], 'Pa': [0], 'U': [0], 'Np': [0], 'Pu': [0], 'Am': [0], 'Cm': [0], 'Bk': [0], 'Cf': [0], 'Es': [0], 'Fm': [0], 'Md': [0], 'No': [0], 'Lr': [0],
                   'Rf': [0], 'Db': [0], 'Sg': [0], 'Bh': [0], 'Hs': [0], 'Mt': [0], 'Ds': [0], 'Rg': [0], 'Cn': [0], 'Nh': [0], 'Fl': [0], 'Mc': [0], 'Lv': [0], 'Ts': [0], 'Og': [0]}

class UnsaturatedFragmentation:

    def __init__(self) -> None:

        self.cn_valences = list(self.cn_matrix.sum(axis=1))

        self._atomic_valences = atomic_valences

        self.unsaturated_fragments = self.get_connected_unsaturated_atoms()

        self.del_unsaturated_fragmentation_variables()

    def del_unsaturated_fragmentation_variables(self):

        del self.unsaturated_graph

        del self.unsaturated_graph_dict

        del self._atomic_valences 

    def get_connected_unsaturated_atoms(self):

        self.construct_unsaturated_graph()

        connected_components = nx.connected_components(self.unsaturated_graph)

        connected_components = [fragment for fragment in connected_components if len(fragment) >= 2]

        return connected_components

    def construct_unsaturated_graph(self):

        self.unsaturated_graph_dict = {i: [x[0] for x in np.argwhere(
            self.cn_matrix[i] == 1)] for i in range(self.n_atoms)}

        self.delete_saturated_atoms()

        nx_graph = nx.Graph()

        nx_graph.add_nodes_from(self.unsaturated_graph_dict.keys())

        edges = [(i, j) for i in self.unsaturated_graph_dict.keys()
                 for j in self.unsaturated_graph_dict[i] if (j > i) & (j in self.unsaturated_graph_dict.keys())]

        nx_graph.add_edges_from(edges)

        self.unsaturated_graph = nx_graph


    def delete_saturated_atoms(self):

        keys = list(self.unsaturated_graph_dict.keys())

        for atom in keys:

            element = self.atoms[atom]

            if (len(self._atomic_valences[element]) == 1) & (self._atomic_valences[element][0] == self.cn_valences[atom]):

                del self.unsaturated_graph_dict[atom]

            elif element == "H":

                del self.unsaturated_graph_dict[atom]


            
    




from curses import meta
import numpy as np
import networkx as nx

metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
                   "Tl", "PB","Bi","Po","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf",
                   "Db", "Sg","Bh","Hs","Mt","Ds","Rg","Cn","Uut","Fl","Lv"}

class MolecularGraph:
    """
    A class to represent the molecule as a graph.

    Args:
        _n_atoms (int): number of atoms in graph
        graph (dict): graph represanting the molecule
        _nx_graph (nx.Graph): Networkx Graph object
        distance_matrix (np.ndarray): distance matrix representing the graph distance between two atoms, distance_matrix_ij == n , if graph distance between i and j is equal to n.
    
    Methods:
        detect_rings(): Detects atomic rings in molecular graph. -> list
        without_certain_atoms(centers: list): Removes center atoms and any connection to the center atoms in graph. -> dict
    """
    def __init__(self, cn_matrix: np.ndarray, atoms: np.ndarray) -> None:
        """
        Constructs all the necassary attributes for the MolecularGraph object. 

        Args:
            cn_matrix (np.ndarray): matrix representing the bonded atoms, cn_matrix_ij == 1 , if bond between i and j 
        """

        self._n_atoms = len(cn_matrix) 

        self.atoms = atoms       
        
        self.graph = {i: [x[0] for x in np.argwhere(cn_matrix[i] == 1)] for i in range(self._n_atoms)}

        self._nx_graph = nx.Graph()

        self._nx_graph.add_nodes_from(np.arange(self._n_atoms))

        edges = []

        for i in range(self._n_atoms):

            for j in self.graph[i]:

                if j > i: 

                    edges.append((i, j))

        self._nx_graph.add_edges_from(edges)

        self._nx_graph_wo_metall = nx.Graph()

        self._nx_graph_wo_metall.add_nodes_from(np.arange(self._n_atoms))

        edges = []

        for i in range(self._n_atoms):

            for j in self.graph[i]:

                if (j > i) & (self.atoms[i] not in metall_elements) & (self.atoms[j] not in metall_elements):

                    edges.append((i, j))

        self._nx_graph_wo_metall.add_edges_from(edges)

        self.distance_matrix = self.calculate_distance_matrix()

    def calculate_distance_matrix(self, wo_metall=True):

        if wo_metall == True:

            distances_dict = dict(nx.all_pairs_shortest_path_length(self._nx_graph))

        else:

            distances_dict = dict(nx.all_pairs_shortest_path_length(self._nx_graph_wo_metall))

        distance_matrix = []

        for _, distances in distances_dict.items():

            distances_row = []

            for i in range(self._n_atoms):

                try:

                    distances_row.append(distances[i])

                except KeyError:

                    distances_row.append(9999999)

            distance_matrix.append(distances_row)

        return np.array(distance_matrix)


    def detect_rings(self) -> list:
        """
        Detects atomic rings in molecular graph. 

        Returns:
            list: list of list, representing a ring and the atoms in that ring with their indices. 
        """
        
        shorter_ring_basis  = []

        self.cycle_basis = nx.cycle_basis(self._nx_graph_wo_metall)

        ring_atoms = list(set([atom for cycle in self.cycle_basis for atom in cycle]))

        atoms_smallest_ring_length = self.minimum_ring_length_per_atom(ring_atoms)

        for atom in ring_atoms:

            atoms_queue = self.set_up_queue(atom, ring_atoms)

            while len(atoms_queue) > 0:

                current_ring = atoms_queue[-1].copy()
                
                latest_atom = current_ring[-1]

                del atoms_queue[-1]

                for adjacent_atom in self.graph[latest_atom]:

                    if (adjacent_atom not in ring_atoms):

                        continue
                    
                    elif (adjacent_atom == atom) & (len(current_ring) > 2):

                        for new_ring_atom in current_ring:

                            if atoms_smallest_ring_length[new_ring_atom] > len(current_ring):

                                atoms_smallest_ring_length[new_ring_atom] = len(current_ring)

                        shorter_ring_basis.append(current_ring)

                    elif adjacent_atom in current_ring:

                        continue

                    if (len(current_ring) > atoms_smallest_ring_length[atom]):

                        continue
                    
                    expanded_ring = list(np.concatenate((current_ring, [adjacent_atom])))

                    if (sorted(expanded_ring) not in [sorted(x) for x in shorter_ring_basis]):

                        atoms_queue.append(expanded_ring)

        return self.ring_basis_refinement(shorter_ring_basis, atoms_smallest_ring_length)


    def minimum_ring_length_per_atom(self, all_ring_atoms):

        dict = {key: 999999 for key in all_ring_atoms}

        for atom in all_ring_atoms:

            for ring in self.cycle_basis:

                if (atom in ring) & (len(ring) < dict[atom]):

                    dict[atom] = len(ring)

        return dict


    def set_up_queue(self, i, all_ring_atoms):

        queue = []

        for adjacent_atom_start in self.graph[i]:

            if adjacent_atom_start in all_ring_atoms:

                queue.append([i, adjacent_atom_start])

        return queue

    def ring_basis_refinement(self, basis, ring_len_dict):

        final_ring_basis = basis.copy()

        for ring in basis:

            should_be_removed = []

            for key in ring:

                
                if (len(ring) > ring_len_dict[key]):

                    should_be_removed.append(True)
                
                else:

                    should_be_removed.append(False)

            if (np.array(should_be_removed).all() == True):

                final_ring_basis.remove(ring)

        return final_ring_basis

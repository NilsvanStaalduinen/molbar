import numpy as np
import networkx as nx
from scipy.stats import rankdata
from molbar.helper.rank import Rank


class Fragmentation:
    """
    Class for the Fragmentation procedure for a given molecule.

    Methods:

    """

    def __init__(self, n_atoms: int, graph: dict, double_bonds: np.ndarray, triple_bonds: np.ndarray, rings: list, distance_matrix: np.ndarray, cn_matrix: np.ndarray, priorities: np.ndarray, geometry_classes: list):
        """
        Constructs all necassary attributes for the Fragmentation class. 

        Args:
            n_atoms (int): number of atoms
            graph (dict): graph representing the molecule
            double_bonds (np.ndarray): np.ndarray of list containing indices of double bond atoms.
            triple_bonds (np.ndarray): np.ndarray of list containing indices of triple bond atoms. 
            rings (list): list of list, representing a ring and the atoms in that ring with their indices.
            distance_matrix (np.ndarray):  distance matrix
            priorities (np.ndarray): list of atomic priorities
        """

        self._n_atoms = n_atoms

        self._graph = graph

        self._double_bonds = double_bonds

        self._triple_bonds = triple_bonds

        self._rings = rings

        self._distance_matrix = distance_matrix

        self._cn_matrix = cn_matrix

        self._priorities = priorities

        self._geometry_classes = geometry_classes

        self.pre_fragment_center_atoms, self.pre_fragment_type = self.fragmentate()

        self._merged_fragments, self._merged_fragment_adjacent_atoms, self._merged_fragment_center_atoms, self.fragment_distance_matrix = self.merge_fragments(self.pre_fragment_center_atoms)

        self._types = self.get_fragment_types()

        self._constraints = self.add_constraints_in_fragment()

        self._core_atoms_for_adjacent_atoms, self._bonds = self.get_bonding_information()

        self._priorities_of_atoms_in_fragments = self.get_priorities_of_atoms_in_fragment()

        self._priorities_of_fragments = self.get_fragment_priority()

        
    def fragmentate(self) -> tuple:
        """
        Fragmentates a molecule into fragments of type "double bond", "triple bond", "ring", "atom".

        Returns:
            tuple of fragments (list), fragment_adjacent_atoms (list), fragment_center_atoms (list), fragment_type (list) 
        """

        fragment_center_atoms = []

        fragment_type = []

        for double_bond in self._double_bonds:

            if (self.check_same_ring(double_bond) == False) & (len(self._graph[double_bond[0]]) > 1) & (len(self._graph[double_bond[1]]) > 1):
                
                fragment_center_atoms.append(double_bond)

                fragment_type.append("double_bond")

        for triple_bond in self._triple_bonds:

            if (self.check_same_ring(double_bond) == False) & (len(self._graph[triple_bond[0]]) > 0) & (len(self._graph[triple_bond[1]]) > 0):

                #fragment_center_atoms.append(triple_bond)
                #fragment_type.append("triple_bond")
                pass

        for ring in self._rings:

            fragment_center_atoms.append(ring)

            fragment_type.append("ring")

        single_fragment_atoms = list(
            set(range(self._n_atoms)) - set([j for sub in fragment_center_atoms for j in sub]))

        for atom in single_fragment_atoms:

            if len(self._graph[atom]) >= 3:

                fragment_center_atoms.append([atom])

                fragment_type.append("atomic")

        return fragment_center_atoms, fragment_type
        

    def merge_fragments(self, fragment_center_atoms: list):
        """
        Merges fragments if center atoms are part of more than one fragment. 

        Args:
            fragment_center_atoms (_type_): atomic indices of center atoms

        Returns:
            tuple:  lists of list containing atomic indices of combined center and adjacent atoms, 
            lists of list containing atomic indices of adjacent atoms, lists of list containing atomic indices of center atoms,
            2D np.array of shape (n_fragments, n_fragments) representing the distances between fragments.   
        """        

        fragment_graph = nx.Graph()

        fragments = list(range(len(fragment_center_atoms)))

        fragment_graph.add_nodes_from(fragments)

        edges = []

        for i in fragments:

            for j in fragments:

                if j > i:

                    intersection = list(
                        set(fragment_center_atoms[i]).intersection(fragment_center_atoms[j]))

                    if len(intersection) >= 1:

                        edges.append([i, j])

        fragment_graph.add_edges_from(edges)

        merged_fragments_ids = [
            list(c) for c in nx.connected_components(fragment_graph)]

        merged_fragments = []

        merged_fragment_adjacent_atoms = []

        merged_fragment_center_atoms = []

        for merged_fragments_id in merged_fragments_ids:

            new_center_atoms = np.unique(
                [atom for id in merged_fragments_id for atom in fragment_center_atoms[id]]).tolist()

            new_fragmented_atoms, new_adjacent_atoms = self.get_fragments(
                new_center_atoms)

            merged_fragments.append(new_fragmented_atoms)

            merged_fragment_adjacent_atoms.append(new_adjacent_atoms)

            merged_fragment_center_atoms.append(new_center_atoms)

        return merged_fragments, merged_fragment_adjacent_atoms, merged_fragment_center_atoms, self.get_fragment_distances(merged_fragment_center_atoms)

    def add_constraints_in_fragment(self):

        double_bond_indices = np.where(np.array(self.pre_fragment_type) == "double_bond", True, False)

        double_bond_fragments = [self.pre_fragment_center_atoms[idx] for idx, condition in enumerate(double_bond_indices) if condition == True]

        constraints = []

        for i, fragment in enumerate(self._merged_fragments):

            fragment_constraint = []

            if self._types[i] == "conglomerate":

                for double_bond in double_bond_fragments:

                    db_in_fragment = np.all([True if atom in fragment else False for atom in double_bond])

                    if db_in_fragment == True:

                        all_atoms = np.unique(np.array([self._graph[db_atom] for db_atom in double_bond]).flatten()).tolist()

                        fragment_constraint.append([all_atoms, "bond"])

                for atom in fragment:

                    if self._geometry_classes[atom] in ["square_planar", "octahedral"]:

                        adjacent_atoms = self._graph[atom]

                        fragment_constraint.append([[atom] + adjacent_atoms, "atomic"])

            constraints.append(fragment_constraint)

        return constraints

    def get_fragment_types(self):
        """
        For a given fragment, determines the type: either atomic (single atom), bond (referring to one bond), conglomerate (more than two atoms).

        Returns:
            list: list of fragment types
        """        

        types =[]

        for i in range(len(self._merged_fragment_center_atoms)):

            center_atoms = self._merged_fragment_center_atoms[i]

            if len(center_atoms) == 1:

                types.append("atomic")

            elif len(center_atoms) == 2:

                types.append("bond")

            else:

                types.append("conglomerate")

        return types
        
    def return_fragments(self):
        """
        Collects information about all fragment and put all of it into a list of dicts. 

        Returns:
            list: contains dicts for all fragments with keys "center atoms", "adjacent_atoms", "atom_priorities", "fragment_priority", "type", "geometry_class" (if atomic type)
            np.ndarray: distance matrix between fragments. 
        """        

        fragments_info = []

        for i in range(len(self._merged_fragments)):

            core_atoms, adjacent_atoms, core_atoms_for_adjacent_atoms, all_fixed_atoms, bonds, constraints = self.reindex_atoms(self._merged_fragments[i], self._merged_fragment_center_atoms[i], self._merged_fragment_adjacent_atoms[i],  self._core_atoms_for_adjacent_atoms[i], self._bonds[i], self._constraints[i])

            fragment_graph = self.get_fragment_graph(bonds)

            fragment_info = {
                "all_atoms": self._merged_fragments[i],
                "core_atoms": core_atoms,
                "adjacent_atoms": adjacent_atoms,
                "atom_priorities": np.array(self._priorities_of_atoms_in_fragments[i]),
                "fragment_priority": self._priorities_of_fragments[i],
                "core_atoms_for_adjacent_atoms": core_atoms_for_adjacent_atoms,
                "all_fixed_atoms": all_fixed_atoms,
                "bonds": bonds,
                "graph": fragment_graph, 
                "type": self._types[i],
                "constraints": constraints
            }

            fragments_info.append(fragment_info)

        return fragments_info, self.fragment_distance_matrix

    def get_fragment_graph(self, bonds):

        atoms_in_fragment = list(set([atom for bond in bonds for atom in bond]))

        fragment_graph = {}

        for key in atoms_in_fragment:

            adjacent_atoms = []

            for bond in bonds:

                if key in bond:

                    for atom in bond:

                        if atom != key:

                            adjacent_atoms.append(atom)

            fragment_graph[key] = adjacent_atoms
                    
        return fragment_graph


    def reindex_atoms(self, all_atoms, core_atoms, adjacent_atoms, core_atoms_for_adjacent_atoms, bonds, constraints):

        core_atoms = np.array([all_atoms.index(atom) for atom in core_atoms])

        adjacent_atoms = np.array([all_atoms.index(atom) for atom in adjacent_atoms])

        bonds = [[all_atoms.index(bond[0]), all_atoms.index(bond[1])] for bond in bonds]

        core_atoms_for_adjacent_atoms = {all_atoms.index(key): all_atoms.index(value) for key, value in core_atoms_for_adjacent_atoms.items()}
        
        constraints = [[[all_atoms.index(atom) for atom in constraint[0]], constraint[1]] for constraint in constraints]

        all_fixed_atoms = np.unique([atom for constraint in constraints for atom in constraint[0]])

        core_atoms = np.array(list(set(core_atoms) - set(all_fixed_atoms)))

        return core_atoms, adjacent_atoms, core_atoms_for_adjacent_atoms, all_fixed_atoms,  bonds, constraints

    def get_bonding_information(self):

        core_atoms_for_adjacent_atoms = []

        bonds = []

        for i in range(len(self._merged_fragments)):

            core_atoms_for_adjacent_atoms.append({adjacent_atom: core_atom for core_atom in self._merged_fragment_center_atoms[i] for adjacent_atom in self._merged_fragment_adjacent_atoms[i] if adjacent_atom in self._graph[core_atom]})

            bond_in_fragment = []

            fragment_atoms = self._merged_fragments[i]

            for j in fragment_atoms:

                for k in np.argwhere(self._cn_matrix[j] == 1):

                    if (k[0] > j) & (k[0] in fragment_atoms):

                        bond_in_fragment.append([j,k[0]])

            bonds.append(bond_in_fragment)

        return core_atoms_for_adjacent_atoms, bonds
         

    def get_priorities_of_atoms_in_fragment(self) -> list:
        """
        Prioritizes adjacent atoms of a fragment.

        Returns:
            list: priorities of atoms in a fragment.
        """

        priorities_of_atoms_in_fragments = [
            list(self._priorities[atoms]) for atoms in self._merged_fragments]

        return [list(rankdata(priorities_of_atoms_in_fragment, method="min", axis=0)) for priorities_of_atoms_in_fragment in priorities_of_atoms_in_fragments]

    def get_fragment_priority(self) -> list:
        """
        Determines priorities of fragments.

        Returns:
            list: priorities of fragments
        """

        priorities_of_atoms_in_fragments = [
            list(sorted(self._priorities[atoms], reverse=True)) for atoms in self._merged_fragments]

        max_number_of_atoms_in_fragment = 0

        for j in range(len(priorities_of_atoms_in_fragments)):

            max_number_of_atoms_in_fragment = max(
                max_number_of_atoms_in_fragment, len(priorities_of_atoms_in_fragments[j]))

        filler = [0] * max_number_of_atoms_in_fragment

        equalized_priorities_of_atoms_in_fragments = [
            sublist[:max_number_of_atoms_in_fragment] + filler[len(sublist):] for sublist in priorities_of_atoms_in_fragments]
        
        return Rank(equalized_priorities_of_atoms_in_fragments).get_ranking()

    def get_fragments(self, center_atoms: list) -> tuple:
        """
        Collects adjacent atoms of a fragment.

        Args:
            center_atoms (list): list of center atoms of a fragment

        Returns:
            tuple: fragmented_atoms (list), adjacent_atoms (list)
        """

        adjacent_atoms = np.unique(np.concatenate([self._graph[atom]
                                                   for atom in center_atoms])).tolist()

        filtered_adjacent_atoms = [
            atom for atom in adjacent_atoms if atom not in center_atoms]
        
        if len(filtered_adjacent_atoms) > 0:
            fragmented_atoms = np.concatenate(
                (center_atoms, filtered_adjacent_atoms)).tolist()

            return (fragmented_atoms, filtered_adjacent_atoms)
        else:

            return center_atoms, []

    def get_fragment_distances(self, fragment_center_atoms) -> np.ndarray:
        """
        Calculates distance matrix for fragments.

        Returns:
            np.ndarray: fragment distance matrix
        """
        fragment_distance_matrix = np.array([[np.min(self._distance_matrix[np.ix_(center_atoms1, center_atoms2)])
                                             for center_atoms1 in fragment_center_atoms] for center_atoms2 in fragment_center_atoms])
        return fragment_distance_matrix

    def check_same_ring(self, atomic_indices: list) -> bool:
        """
        Checks if atomic indices are part of same ring. 

        Args:
            atomic_indices (list): list of atomic indices

        Returns:
            bool: if atomic indices in same ring, returns True, else False.
        """

        rings_with_atomic_indices = [ring for ring in self._rings if all(
            atom in ring for atom in atomic_indices)]

        if len(rings_with_atomic_indices) > 0:

            return True

        else:
            return False

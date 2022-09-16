import numpy as np
from molbar.coordinates.vector import Vector
from molbar.molecules.molecular_graph import MolecularGraph


class Complex:
    """

    Methods:

    """

    def __init__(self, metall_index: int, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, rank: np.ndarray, Graph: MolecularGraph) -> None:
        """
        Constructs all the necassary attributes for the local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

        Args:
            n_atoms (int): number of atoms in the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray): cartesian coordinates of the molecule

        """

        self.natoms = n_atoms

        self.complex_geometry = geometry 
             
        self.atoms = atoms

        self.MolGraph = Graph

        self.rank = rank

        self.local_graph = np.array(self.MolGraph.graph[metall_index])

        self.distance_matrix_wo_metall = self.MolGraph.calculate_distance_matrix(wo_metall=False)

        self.merged_atom_groups = self.merge_atoms()

        self.merged_geometry, self.merged_rank, self.merged_elements = self.merge_geometry()

    
    def merge_geometry(self):

        group_indices = []

        for group in self.merged_atom_groups:

            bool_indices = np.isin(self.local_graph, group)

            indices = np.argwhere(bool_indices == True).flatten()+1

            group_indices.append(indices)

        flatten_group_indices = [atom for group in group_indices for atom in group]

        single_atoms = list(set(range(0, self.natoms)) - set(flatten_group_indices))

        merged_geometry = [self.complex_geometry[atom] for atom in single_atoms]

        merged_elements = [self.atoms[atom] for atom in single_atoms]

        merged_rank = [self.rank[atom] for atom in single_atoms if atom != 0] 

        for group in group_indices:

            groups_geometry = self.complex_geometry[group]

            merged_vector = np.mean(groups_geometry, axis=0)

            groups_rank = self.rank[group]

            merged_group_rank = np.mean(groups_rank)

            merged_geometry.append(merged_vector)

            merged_rank.append(merged_group_rank)

            merged_elements.append("X")

        return np.array(merged_geometry), np.array(merged_rank), np.array(merged_elements)



    def merge_atoms(self):

        all_angles = []

        all_pairs = []

        for i in range(1,self.natoms):

            for j in range(1,self.natoms):

                if j > i:

                    angle = Vector(self.complex_geometry[[i,0,j]]).calculate_angle()

                    atom_pair = self.local_graph[[i-1,j-1]]

                    if (angle < 70.) & (self.distance_matrix_wo_metall[atom_pair[0], atom_pair[1]] <= 2):

                        all_angles.append(angle)

                        all_pairs.append(self.local_graph[[i-1,j-1]])
                      
        selected_atoms = np.unique(all_pairs)
 
        selected_pairs = np.array(all_pairs)

        visited = [False]*len(all_pairs)

        final_pairs = []

        for i in range(len(selected_pairs)):

            if visited[i] == False:

                visited[i] = True

                merged_pairs = np.unique(selected_pairs[i]).tolist()

                flatten_final_pairs = [atom for pair in final_pairs for atom in pair]

                if (merged_pairs[0] not in flatten_final_pairs) & (merged_pairs[1] not in flatten_final_pairs) :

                    _, neighbour_atoms = np.where(self.distance_matrix_wo_metall[merged_pairs,:] == 1)

                    if len(neighbour_atoms) > 0:

                        for atom in neighbour_atoms:

                            if (atom in selected_atoms) and (atom not in np.unique(merged_pairs)):

                                pair_id, _ = np.where(selected_pairs == atom)

                                for id in pair_id:

                                    if visited[id] == False:

                                        visited[id] = True

                                        merged_pairs.extend(selected_pairs[id])

                        final_pairs.append(np.unique(merged_pairs).tolist())

        return final_pairs




            







    
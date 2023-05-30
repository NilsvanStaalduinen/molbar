import numpy as np
import networkx as nx
from molbar.helper.coulomb_matrix import ColoumbMatrix

class Topography(ColoumbMatrix):

    
    def calc_topography_spectrum_configuration(self, indices) -> np.ndarray:
        """
        This method calculates the topography spectrum for the absolute configuration of the fragments

        Args:
        indices (np.ndarray): A 1D numpy array containing the indices.

        Returns:
        A 1D numpy array containing the topography spectrum for the absolute configuration of the fragments.
        """

        nx_graph = nx.Graph()

        nx_graph.add_nodes_from(range(self.n_fragments))

        for i, j in zip(*np.where(self.fragment_cn_matrix > 0)):

            nx_graph.add_edge(i, j)
        
        graph_distance_matrix = nx.floyd_warshall_numpy(nx_graph)

        np.fill_diagonal(graph_distance_matrix, 1)

        graph_coulomb_matrix = 1 / graph_distance_matrix

        barcode_matrix = np.zeros((self.n_fragments, self.n_fragments))

        matrix_diagonal = indices * self.fragment_priorities

        atomic_matrix = np.zeros((self.n_fragments, self.n_fragments))

        atomic_matrix[:, :] =  matrix_diagonal

        atomic_matrix = 0.5 * (atomic_matrix + atomic_matrix.transpose())

        np.fill_diagonal(atomic_matrix, matrix_diagonal)

        barcode_matrix = graph_coulomb_matrix * atomic_matrix

        spectrum = np.round(np.linalg.eigvalsh(barcode_matrix)).astype(int)

        return spectrum



    def calc_topography_spectrum_coulomb(self):

        """
        This method calculates the topography spectrum for the Coulomb matrix of the fragments.

       Returns:
            A 1D numpy array containing the topography spectrum for the absolute configuration of the fragments.
        """

        coulomb_matrix = np.zeros((self.n_atoms, self.n_atoms))

        for core_atoms, adjacent_atoms, geometry in zip(self.fragment_indices, self.fragment_adjacent_atoms, self.final_geometries):
            
            all_atoms = core_atoms + adjacent_atoms

            n_all_atoms = len(all_atoms)

            # Compute the Coulomb matrix
            fragment_coulomb_matrix = self.get_coulomb_matrix(n_all_atoms, geometry)

            coulomb_matrix[np.ix_(all_atoms, all_atoms)] = fragment_coulomb_matrix

        np.fill_diagonal(coulomb_matrix, 1)

        barcode_matrix = np.zeros((self.n_atoms, self.n_atoms))

        matrix_diagonal = (self.cn_valences+1)*self.nuclei_charges

        atomic_matrix = np.zeros((self.n_atoms, self.n_atoms))

        atomic_matrix[:, :] =  matrix_diagonal

        atomic_matrix = 0.5 * (atomic_matrix + atomic_matrix.transpose())

        np.fill_diagonal(atomic_matrix, matrix_diagonal)

        barcode_matrix = coulomb_matrix * atomic_matrix

        spectrum = np.linalg.eigvalsh(barcode_matrix)*10

        for i, eps in enumerate(spectrum):

            if eps < 0.0:
                
                dev = -0.5 - (eps - int(eps))

                if dev < 1e-2:

                    spectrum[i] = int(eps) - 0.5
            else:

                dev = 0.5 - (eps - int(eps))

                if dev < 1e-2:

                    spectrum[i] = int(eps) + 0.5

        return np.round(spectrum).astype(int)

import numpy as np

class Refinement:

    def __init__(self) -> None:

        self.cn_matrix = self.cn_matrix.copy()

    def get_refined_cn_matrix(self) -> np.ndarray:      

        matrix = np.zeros((len(self.graph.keys()), len(self.graph.keys())))

        for key in self.graph.keys():

            for adjacent_atom in self.graph[key]:

                matrix[key, adjacent_atom] = 1

        return matrix

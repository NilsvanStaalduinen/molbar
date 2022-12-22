import numpy as np
from molbar.graph.tdgraph import TDGraph


class Molecule(TDGraph):

    def __init__(self) -> None:

        TDGraph.__init__(self)
        
        self.fragment_priorities = np.array([4,1,1,1,1])

        self.fragment_indices = np.array([])

        self.fragment_distances = np.array([[0,1,1,1,1], [1,0,2,2,2],[1,2,0,2,2],[1,2,2,0,2],[1,2,2,2,0]])

        self.enantiomeric_indices = np.array([1, -1 , 0, 1, 1])

        self.diastereomeric_indices = np.array([10000.0, 600.0, 300.0, 700.0, 400.0])

        self.n_fragments = len(self.fragment_priorities)


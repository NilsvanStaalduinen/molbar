import numpy as np
from molbar.io.xyzfile import XYZ

class TDGraph(XYZ):

    def __init__(self) -> None:

        XYZ.__init__(self, self.file)

        self.cn_matrix = np.array([[0,1,1,1,1], [1,0,0,0,0],[1,0,0,0,0],[1,0,0,0,0],[1,0,0,0,0]])

        self.double_bonds = []

        self.triple_bonds = []

        self.graph = {}

        self.distances = np.array([])
        
        self.rings = []

        self.geometry_classes = []



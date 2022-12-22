import numpy as np
from molbar.io.xyzfile import XYZ
from molbar.graph.odgraph import ODGraph
from molbar.vsper.vsepr import VSEPR

class TDGraph(XYZ, ODGraph, VSEPR):

    def __init__(self) -> None:

        XYZ.__init__(self, self.file)

        ODGraph.__init__(self)

        VSEPR.__init__(self)

        self.constrained_angles = {0: [[1,2, 109.5], [1,3, 109.5], [1,4, 109.5]], 1: [], 2: [], 3: [], 4: []}

        self.constrained_dihedrals = {}
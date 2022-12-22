import numpy as np
from molbar.io.xyzfile import XYZ
from molbar.graph.odgraph import ODGraph

class TDGraph(XYZ, ODGraph):

    def __init__(self) -> None:

        XYZ.__init__(self, self.file)

        ODGraph.__init__(self)

        self.geometry_classes = []



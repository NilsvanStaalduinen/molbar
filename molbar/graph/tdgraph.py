import numpy as np
from molbar.io.xyzfile import XYZ
from molbar.graph.odgraph import ODGraph
from molbar.vsper.vsepr import VSEPR
from molbar.vsper.angles import Angles
from molbar.vsper.repulsion import Repulsion

class TDGraph(XYZ, ODGraph, VSEPR, Angles, Repulsion):

    def __init__(self) -> None:

        XYZ.__init__(self, self.file)

        ODGraph.__init__(self)

        VSEPR.__init__(self)

        Angles.__init__(self)

        Repulsion.__init__(self)
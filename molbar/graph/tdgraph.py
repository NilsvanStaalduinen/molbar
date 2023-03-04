import numpy as np
from molbar.io.xyzfile import XYZ
from molbar.graph.odgraph import ODGraph
from molbar.vsper.vsepr import VSEPR
from molbar.vsper.contraints import Constraints
from molbar.vsper.repulsion import RepulsionConstraints

class TDGraph(XYZ, ODGraph, VSEPR, Constraints,RepulsionConstraints):

    def __init__(self) -> None:

        XYZ.__init__(self, self.file)

        ODGraph.__init__(self)

        VSEPR.__init__(self)

        Constraints.__init__(self)

        RepulsionConstraints.__init__(self)

        self.constrained_dihedrals = {}
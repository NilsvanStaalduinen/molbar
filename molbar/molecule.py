import numpy as np
from molbar.graph.tdgraph import TDGraph
from molbar.fragmentation.fragments import Fragments
from molbar.properties.priorities import Priorities


class Molecule(TDGraph, Fragments, Priorities):

    def __init__(self) -> None:

        TDGraph.__init__(self)

        Priorities.__init__(self)

        Fragments.__init__(self)

        self.enantiomeric_indices = np.random.randint(-1, 1, self.n_fragments)

        self.diastereomeric_indices = np.random.randint(-100, 100, self.n_fragments)

        


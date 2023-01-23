import numpy as np
from molbar.graph.tdgraph import TDGraph
from molbar.fragmentation.fragments import Fragments
from molbar.properties.priorities import Priorities
from molbar.idealization.categorization import Categorization
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography
from molbar.exceptions.error import NoFragments

class Molecule(TDGraph, Fragments, Priorities, Categorization, Topology, Topography):

    def __init__(self) -> None:

        TDGraph.__init__(self)

        Priorities.__init__(self)

        Topology.__init__(self)

        try:

            Fragments.__init__(self)

            Categorization.__init__(self)

            Topography.__init__(self)

        except NoFragments:

            self.enantiomeric_spectrum = []

            self.diastereomeric_spectrum  = []

            

       

        
        


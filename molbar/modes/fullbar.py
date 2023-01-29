import pkg_resources
from molbar.graph.tdgraph import TDGraph
from molbar.fragmentation.fragments import Fragments
from molbar.properties.priorities import Priorities
from molbar.idealization.categorization import Categorization
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography
from molbar.exceptions.error import NoFragments

class FullBar(TDGraph, Fragments, Priorities, Categorization, Topology, Topography):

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

        self.concat_fullbar()


    def concat_fullbar(self):

            topology_barcode = " ".join([str(eps)
                                        for eps in self.topology_spectrum])

            tautomer_barcode = " ".join([str(eps)
                                        for eps in self.tautomer_spectrum])

            enantiomeric_barcode = " ".join(
                [str(eps) for eps in self.enantiomeric_spectrum])

            diastereomeric_barcode = " ".join(
                [str(eps) for eps in self.diastereomeric_spectrum])

            version = pkg_resources.require("molbar")[0].version

            self.identifier = f"MolBar | {version} | {topology_barcode} | {tautomer_barcode} | {diastereomeric_barcode} | {enantiomeric_barcode} "

            

       

        
        


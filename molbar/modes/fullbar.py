import pkg_resources
from molbar.graph.tdgraph import TDGraph
from molbar.fragmentation.fragments import Fragments
from molbar.properties.priorities import Priorities
from molbar.idealization.categorization import Categorization
from molbar.barcodes.topography import Topography
from molbar.exceptions.error import NoFragments

class FullBar(TDGraph, Fragments, Priorities, Categorization, Topography):

    def __init__(self):

        TDGraph.__init__(self)
        Fragments.__init__(self)
        Priorities.__init__(self)
        Categorization.__init__(self)
        Topography.__init__(self)
  
    def get_fullbar(self):
            
            self.prepare_fullbar()

            self.concat_fullbar()

    def concat_fullbar(self):
         
        topology_barcode = " ".join([str(eps)
                                        for eps in self.topology_spectrum])

        tautomer_barcode = " ".join([str(eps)
                                    for eps in self.tautomer_spectrum])

        enantiomeric_barcode = " ".join(
            [str(eps) for eps in self.absolute_configuration_spectrum])

        diastereomeric_barcode = " ".join(
            [str(eps) for eps in self.relative_configuration_spectrum])

        version = pkg_resources.require("molbar")[0].version

        return f"MolBar | {version} | {topology_barcode} | {tautomer_barcode} | {diastereomeric_barcode} | {enantiomeric_barcode} "

    def prepare_fullbar(self):

        self.define_TDgraph()

        self.calculate_priorities()

        try:

            self.define_fragments()

            self.categorize_fragments()

            self.absolute_configuration_spectrum = self.calc_topography_spectrum(self.absconf_indices, with_priorities=True)

            self.relative_configuration_spectrum = self.calc_topography_spectrum(self.relconf_indices, with_priorities=False)

        except NoFragments:

            self.absolute_configuration_spectrum = []

            self.relative_configuration_spectrum  = []

        self.identifier = self.concat_fullbar()

            

       

        
        


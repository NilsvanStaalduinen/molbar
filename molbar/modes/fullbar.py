from importlib.metadata import version 
from molbar.graph.tdgraph import TDGraph
from molbar.fragmentation.fragments import Fragments
from molbar.properties.priorities import Priorities
from molbar.idealization.categorization import Categorization
from molbar.barcodes.topography import Topography
from molbar.exceptions.error import NoFragments
from collections import Counter

class FullBar(TDGraph, Fragments, Priorities, Categorization, Topography):

    def __init__(self): 
        """
        This class implements the fullbar mode.
        """

        TDGraph.__init__(self)
        Fragments.__init__(self)
        Priorities.__init__(self)
        Categorization.__init__(self)
        Topography.__init__(self)
  
    def get_fullbar(self):
        """
        This method computes the full MolBar.

        """

        # Init all calculations (graph, idealization, indices, etc.)
        self.prepare_fullbar()

        # Concatenate the spectra to MolBar
        self.identifier = self.concat_fullbar()

    def concat_fullbar(self):
        
        # Sort the elements by their count
        element_counts = Counter(self.atoms).items()
        # Sort the elements by their count
        sorted_elements = self.sort_element_counts(element_counts)
        # Create the molecular formula
        molecular_formula = ''.join(f'{element}{count}' if count > 1 else element for element, count in sorted_elements)
        # Create the topography barcode
        topology_barcode = " ".join([str(eps)
                                        for eps in self.topology_spectrum])
        # Create the tautomer barcode
        tautomer_barcode = " ".join([str(eps)
                                    for eps in self.tautomer_spectrum])
        
        # Create the relative configuration barcode
        topography_barcode = " ".join(
            [str(eps) for eps in self.topography_spectrum])
        
        # Create the absolute configuration barcode
        absconf_barcode = " ".join(
            [str(eps) for eps in self.absolute_configuration_spectrum])

        mb_version = version('molbar')
        
        return f"MolBar | {mb_version} | {molecular_formula} | {topology_barcode} | {tautomer_barcode} | {topography_barcode} | {absconf_barcode} "

    def prepare_fullbar(self):
        
        # Compute the three dimensional graph
        self.define_TDgraph()
        # Calculated the priorities
        self.calculate_priorities()

        try:    
            # Compute the fragments
            self.define_fragments()
            # Compute the indices after idealization
            self.categorize_fragments()
             # Compute the topography spectrum
            self.topography_spectrum = self.calc_topography_spectrum_coulomb()
            # Compute the absolute configuration spectrum
            self.absolute_configuration_spectrum = self.calc_topography_spectrum_configuration(self.absconf_indices)
            #self.relative_configuration_spectrum = self.calc_topography_spectrum(self.relconf_indices, with_priorities=False)

        except NoFragments:

            self.absolute_configuration_spectrum = []

            self.topography_spectrum  = []

            
    def sort_element_counts(self, element_counts):
        # Sort the element_counts list by the first element, which is the element symbol
        element_counts_sorted = sorted(element_counts, key=lambda x: x[0])

        # Move the tuple with the "H" element symbol to the end of the list
        for i in range(len(element_counts_sorted)):
            if element_counts_sorted[i][0] == "H":
                element_counts_sorted.append(element_counts_sorted.pop(i))
                break

        return element_counts_sorted
       

        
        


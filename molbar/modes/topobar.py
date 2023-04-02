import pkg_resources
from collections import Counter

class TopoBar:

    def get_topobar(self):
        """
        Calculates the TopoBar of the molecule.
        """

        element_counts = Counter(self.atoms)

        sorted_elements = sorted(element_counts.items(), key=lambda x: x[0])

        molecular_formula = ''.join(f'{element}{count}' if count > 1 else element for element, count in sorted_elements)

        topology_barcode = " ".join([str(eps)
                                    for eps in self.topology_spectrum])

        tautomer_barcode = " ".join([str(eps)
                                    for eps in self.tautomer_spectrum])

        version = pkg_resources.require("molbar")[0].version

        self.identifier = f"TopoBar | {version} | {molecular_formula} | {topology_barcode} | {tautomer_barcode}"

            

       

        
        


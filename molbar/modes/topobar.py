import pkg_resources

class TopoBar:

    def get_topobar(self):
        """
        Calculates the TopoBar of the molecule.
        """

        topology_barcode = " ".join([str(eps)
                                    for eps in self.topology_spectrum])

        tautomer_barcode = " ".join([str(eps)
                                    for eps in self.tautomer_spectrum])

        version = pkg_resources.require("molbar")[0].version

        self.identifier = f"TopoBar | {version} | {topology_barcode} | {tautomer_barcode}"

            

       

        
        


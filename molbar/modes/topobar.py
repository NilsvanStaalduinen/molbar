import pkg_resources
from molbar.io.xyzfile import XYZ
from molbar.graph.coordination import Coordination
from molbar.barcodes.topology import Topology

class TopoBar(XYZ, Coordination, Topology):

    def __init__(self) -> None:

        XYZ.__init__(self,self.file)

        Coordination.__init__(self)

        Topology.__init__(self)

        self.concat_topobar()


    def concat_topobar(self):

            topology_barcode = " ".join([str(eps)
                                        for eps in self.topology_spectrum])

            tautomer_barcode = " ".join([str(eps)
                                        for eps in self.tautomer_spectrum])

            version = pkg_resources.require("molbar")[0].version

            self.identifier = f"TopoBar | {version} | {topology_barcode} | {tautomer_barcode}"

            

       

        
        


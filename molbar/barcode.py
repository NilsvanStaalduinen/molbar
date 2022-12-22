import sys
import time
import pkg_resources
from molbar.molecule import Molecule
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography


class MolBar(Molecule, Topology, Topography):

    def __init__(self, file="coord.xyz", debug=False, omb=False, timing=False) -> None:

        self.file = file

        self.debug = debug

        self.omb = omb

        self.timing = timing

        self.calc_molbar()

        self.concat_barcode()

        if self.omb:

            output = self.file.replace(".xyz", ".mb")

            with open(output, 'w') as output_file:

                print(self.molbar, file=output_file)

        else:

            print(self.molbar, file=sys.stdout)

    def return_barcode(self):

        return self.molbar, self.topology_spectrum, self.tautomer_spectrum, self.diastereomeric_spectrum, self.enantiomeric_spectrum

    def calc_molbar(self):

        if self.timing | self.debug:

            start = time.time()

        Molecule.__init__(self)

        Topology.__init__(self)

        Topography.__init__(self)

        if self.timing | self.debug:

            end = time.time()

            duration = round(end-start, 4)

        if (self.timing) & (self.debug == False):

            print("Timing [s]: " + str(duration), file=sys.stderr)

    def concat_barcode(self):

        topology_barcode = " ".join([str(eps)
                                    for eps in self.topology_spectrum])

        tautomer_barcode = " ".join([str(eps)
                                    for eps in self.tautomer_spectrum])

        enantiomeric_barcode = " ".join(
            [str(eps) for eps in self.enantiomeric_spectrum])

        diastereomeric_barcode = " ".join(
            [str(eps) for eps in self.diastereomeric_spectrum])

        version = pkg_resources.require("molbar")[0].version

        self.molbar = f"MolBar | {version} | {topology_barcode} | {tautomer_barcode} | {diastereomeric_barcode} | {enantiomeric_barcode} "

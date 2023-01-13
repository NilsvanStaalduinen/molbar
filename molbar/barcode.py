import sys
import time
import shutil
import os
import pkg_resources
from molbar.molecule import Molecule
from molbar.helper.debug import Debug
from molbar.exceptions.error import MolBarGenerationError


class MolBar(Molecule, Debug):

    def __init__(self, file="coord.xyz", debug=False, omb=False, timing=False) -> None:

        self.file = file

        self.debug = debug

        self.debug_path = self.file.replace(".xyz", "")

        if self.debug:
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path)

        self.omb = omb
        
        self.timing = timing


        try:

            self.calc_molbar()

        except:

            raise MolBarGenerationError(self.file)

        if self.omb:

            output = self.file.replace(".xyz", ".mb")

            with open(output, 'w') as output_file:

                print(self.molbar, file=output_file)

        else:

            print(self.molbar, file=sys.stdout)

    def calc_molbar(self):

        if self.timing | self.debug:

            start = time.time()

        Molecule.__init__(self)

        self.concat_barcode()

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

        if (self.timing):

            print("Timing [s]: " + str(self.duration), file=sys.stderr)

        if self.debug:

            Debug.__init__(self)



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

        #self.molbar = f"MolBar | {version} | {topology_barcode} | {tautomer_barcode} | {diastereomeric_barcode} | {enantiomeric_barcode} "

        self.molbar = f"MolBar | {version} | {topology_barcode} | {tautomer_barcode} | {diastereomeric_barcode}"

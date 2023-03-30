import sys
import time
import shutil
import os
from molbar.modes.fullbar import FullBar
from molbar.modes.topobar import TopoBar
from molbar.modes.confacc import ConfAcc
from molbar.modes.rdkit import RDKit
from molbar.helper.debug import Debug
from molbar.exceptions.error import MolBarGenerationError


class Identifier(FullBar, TopoBar, RDKit, Debug):

    def __init__(self, file="coord.xyz", start_constraints = {}, debug=False, save=False, timing=False, mode="mb") -> None:

        self.file = file

        self.debug = debug

        self.mode = mode

        self.bonds = start_constraints["bonds"]

        self.angles = start_constraints["angles"]

        self.dihedrals = start_constraints["dihedrals"]

        self.ideal_bonds = start_constraints["ideal_bonds"]

        self.ideal_angles = start_constraints["ideal_angles"]

        self.ideal_dihedrals = start_constraints["ideal_dihedrals"]
        
        self.choose_class()

        self.prepare_debug()

        self.save = save
        
        self.timing = timing

        try:

            self.calc_identifier()

        except:

            raise MolBarGenerationError(self.file)

        self.printout()

        if self.mode == "all":

            self.calc_rdkit()

        
    def calc_identifier(self):

        if self.timing | self.debug:

            start = time.time()

        self.ClassMode.__init__(self)

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

        if (self.timing):

            print("Timing [s]: " + str(self.duration), file=sys.stderr)

    def prepare_debug(self):

        self.debug_path = self.file.replace(".xyz", "")

        if self.debug | (self.mode == "confacc"):
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path)

    def printout(self):

        if self.debug | (self.mode == "confacc"):

            Debug.__init__(self)

        if (self.mode != "confacc"):

            if self.save:

                output = self.file.replace(".xyz", ".mb")

                with open(output, 'w') as output_file:

                    print(self.identifier, file=output_file)

            else:

                print(self.identifier, file=sys.stdout)


    def calc_rdkit(self):

        try:

            #RDKit.__init__(self)

            if self.save:

                output = self.file.replace(".xyz", "")

                with open(output+".smi", 'w') as output_file:

                    print(self.smiles, file=output_file)

                with open(output+".inc", 'w') as output_file:

                    print(self.inchi, file=output_file)

            else:

                print(self.smiles, file=sys.stdout)

                print(self.inchi, file=sys.stdout)

        except ValueError:

            print(f"SMILES/InChI failed for molecule {self.file}")
    
    def choose_class(self):

        if self.mode == "topo":

            self.ClassMode = TopoBar

        elif self.mode == "confacc":

            self.ClassMode = ConfAcc

        else:

            self.ClassMode = FullBar

            



    
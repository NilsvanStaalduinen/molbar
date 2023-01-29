import sys
import time
import shutil
import os
from molbar.modes.fullbar import FullBar
from molbar.modes.topobar import TopoBar
from molbar.modes.confacc import ConfAcc
from molbar.helper.debug import Debug
from molbar.exceptions.error import MolBarGenerationError


class Identifier(FullBar, TopoBar, Debug):

    def __init__(self, file="coord.xyz", debug=False, save=False, timing=False, mode="full") -> None:

        self.file = file

        self.debug = debug

        self.mode = mode

        self.choose_class()

        self.debug_path = self.file.replace(".xyz", "")

        if self.debug | (self.mode == "confacc"):
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path)

        self.save = save
        
        self.timing = timing

        try:

            self.calc_identifier()

        except:

            raise MolBarGenerationError(self.file)

        if self.debug | (self.mode == "confacc"):

            Debug.__init__(self)

        if (self.mode != "confacc"):

            if self.save:

                output = self.file.replace(".xyz", ".mb")

                with open(output, 'w') as output_file:

                    print(self.identifier, file=output_file)

            else:

                print(self.identifier, file=sys.stdout)

    def calc_identifier(self):

        if self.timing | self.debug:

            start = time.time()

        self.ClassMode.__init__(self)

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

        if (self.timing):

            print("Timing [s]: " + str(self.duration), file=sys.stderr)

    
    def choose_class(self):

        if self.mode == "full":

            self.ClassMode = FullBar

        elif self.mode == "topo":

            self.ClassMode = TopoBar

        elif self.mode == "confacc":

            self.ClassMode = ConfAcc

            



    
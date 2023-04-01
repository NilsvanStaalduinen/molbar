import time
import shutil
import os
from molbar.modes.fullbar import FullBar
from molbar.modes.topobar import TopoBar
from molbar.modes.confacc import ConfAcc
from molbar.helper.debug import Debug
from molbar.exceptions.error import MolBarGenerationError


class Identifier(FullBar, TopoBar, Debug):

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

        self.save = save
        
        self.timing = timing
    
    def calc_identifier(self):

        self.choose_class()

        self.prepare_debug()

        try:

            self.init_calculation()

        except:

            raise MolBarGenerationError(self.file)

        if self.debug | (self.mode == "confacc"):

            Debug.__init__(self)

        return self.identifier
    

    def init_calculation(self):

        if self.timing | self.debug:

            start = time.time()

        self.ClassMode.__init__(self)

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

    def prepare_debug(self):

        self.debug_path = self.file.replace(".xyz", "")

        if self.debug | (self.mode == "confacc"):
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path) 

    def choose_class(self):

        if self.mode == "topo":

            self.ClassMode = TopoBar

        elif self.mode == "confacc":

            self.ClassMode = ConfAcc

        else:

            self.ClassMode = FullBar

            



    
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

        """
        A class for molecular barcode generation.

        Inherits from the FullBar, TopoBar, and Debug classes.

        Attributes:
            file (str): The path to the input file.
            start_constraints (dict): The dictionary containing the intitial constraints.
            debug (bool): Whether to print debugging information.
            mode (str): The mode to use for the molecular barcode calculation.
            bonds (list): The list of bond constraints.
            angles (list): The list of angle constraints.
            dihedrals (list): The list of dihedral angle constraints.
            ideal_bonds (list): The list of ideal bond lengths.
            ideal_angles (list): The list of ideal bond angles.
            ideal_dihedrals (list): The list of ideal dihedral angles.
            save (bool): Whether to save the result to a file.
            timing (bool): Whether to print the duration of the calculation.
            identifier (str): The calculated molecular barcode.
    """
            
        self.file = file

        self.debug = debug

        self.mode = mode

        self.start_constraints = start_constraints

        self.save = save
        
        self.timing = timing

    def setup_constraints(self):
        """
        Collects the initial constraints and writes them to the corresponding attributes.

        Returns:
            None
        """

        self.bonds = self.start_constraints["bonds"]

        self.angles = self.start_constraints["angles"]

        self.dihedrals = self.start_constraints["dihedrals"]

        self.ideal_bonds = self.start_constraints["ideal_bonds"]

        self.ideal_angles = self.start_constraints["ideal_angles"]

        self.ideal_dihedrals = self.start_constraints["ideal_dihedrals"]
    
    def calc_identifier(self):
        """
        Calculate the molecular identifier for the given molecule with the specified constraints.

        Raises:
            MolBarGenerationError: If an error occurs while generating the molecular identifier.

        Returns:
            str: The molecular barcode as a string.
        """

        self.setup_constraints()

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
        """
        Initializes the calculation by initializing the `ClassMode` object and
        recording the duration of the initialization if `timing` or `debug` is True.

        Returns:
            None
        """

        if self.timing | self.debug:

            start = time.time()

        self.ClassMode.__init__(self)

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

    def prepare_debug(self):
        """
        Prepares the debug directory if `debug` or `mode` is "confacc".

        Returns:
            None
        """

        self.debug_path = self.file.replace(".xyz", "")

        if self.debug | (self.mode == "confacc"):
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path) 

    def choose_class(self):
        """
        Chooses the class to use for the calculation based on the `mode` attribute.
        """

        if self.mode == "topo":

            self.ClassMode = TopoBar

        elif self.mode == "confacc":

            self.ClassMode = ConfAcc

        else:

            self.ClassMode = FullBar

            



    
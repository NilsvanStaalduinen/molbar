import time
import os
from pathlib import Path
import shutil
from molbar.io.filereader import FileReader
from molbar.graph.coordination import Coordination
from molbar.barcodes.topology import Topology
from molbar.modes.fullbar import FullBar
from molbar.modes.topobar import TopoBar
from molbar.helper.debug import Debug
from molbar.exceptions.error import MolBarGenerationError


class Identifier(FileReader, Coordination, Topology, FullBar, TopoBar, Debug):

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
        FileReader.__init__(self)
        Coordination.__init__(self)
        Topology.__init__(self)
        FullBar.__init__(self)
        TopoBar.__init__(self)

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

        if self.start_constraints == {}:

            self.bonds = []

            self.angles = []

            self.dihedrals = []

            self.ideal_bonds = []

            self.ideal_angles = []

            self.ideal_dihedrals = []

        else:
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

        if self.timing | self.debug:

            start = time.time()

        self.setup_constraints()

        self.prepare_debug()

        self.read_file()
        
        self.get_nuclei_charges()

        self.get_masses()

        self.classify_coordination()

        try:

            self.topology_spectrum = self.get_topology_spectrum()

            self.tautomer_spectrum = self.get_tautomer_spectrum()

            self.init_calculation()

        except:

            raise MolBarGenerationError(self.file)

        if self.timing | self.debug:

            end = time.time()

            self.duration = round(end-start, 4)

        if self.debug | (self.mode == "confacc"):

            self.write_debug_file()

        if self.mode != "confacc":

            return self.identifier
    

    def init_calculation(self):
        """
        Initializes the calculation by initializing the `ClassMode` object.
        Returns:
            None
        """

        if self.mode == "topo":

            self.get_topobar()

        elif self.mode == "mb":

            self.get_fullbar()

        elif self.mode == "confacc":

            self.define_molecular_graph()

            self.calculate_priorities()


    def prepare_debug(self):
        """
        Prepares the debug directory if `debug` or `mode` is "confacc".

        Returns:
            None
        """

        parent = Path(self.file).parent
        stem = Path(self.file).stem
        ext = Path(self.file).suffix.replace(".", "")

        self.debug_path = f"{parent}/debug_{stem}_{ext}"

        if self.debug | (self.mode == "confacc"):
            
            if os.path.isdir(self.debug_path):

                shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path) 

        Debug.__init__(self)




    

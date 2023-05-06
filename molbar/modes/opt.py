from molbar.io.filereader import FileReader
from molbar.graph.coordination import Coordination
from molbar.graph.tdgraph import TDGraph
from molbar.idealization.idealization import Idealization
from molbar.fragmentation.types.allene import AlleneFragment
from molbar.fragmentation.types.rings import RingFragment
from molbar.fragmentation.types.double_bonds import DoubleBondFragment
from molbar.properties.priorities import Priorities
from molbar.helper.printer import Printer
import numpy as np
import os 

class FullOpt(FileReader, Coordination, TDGraph, Priorities, RingFragment,DoubleBondFragment, AlleneFragment, Idealization):

    def __init__(self, file:str, start_constraints:dict) -> None:
        """
        A class for full optimization of a molecule.
        
        Args:
            file (str): file path
            constraints (dict): preset constraints
        """
        
        FileReader.__init__(self)

        TDGraph.__init__(self)

        RingFragment.__init__(self)
        
        AlleneFragment.__init__(self)

        # Set the file path.
        self.file = file
        # Set the file name for optimized geometry.
        self.optfilename = os.path.splitext(os.path.basename(self.file))[0]

        # Set the constraints.
        if start_constraints == {}:

            self.bonds = []

            self.angles = []

            self.dihedrals = []

            self.ideal_bonds = []

            self.ideal_angles = []

            self.ideal_dihedrals = []

        else:
            self.bonds = start_constraints["bonds"]

            self.angles = start_constraints["angles"]

            self.dihedrals = start_constraints["dihedrals"]

            self.ideal_bonds = start_constraints["ideal_bonds"]

            self.ideal_angles = start_constraints["ideal_angles"]

            self.ideal_dihedrals = start_constraints["ideal_dihedrals"]

        self.debug_path = os.path.dirname(self.file)

        self.fragment_indices = []

        Idealization.__init__(self, write_trj=True, get_index = False, mkdir_debug_path=False)


    def run_opt(self):
        
        # Read the file for geometry and atoms
        self.read_file()

        # Get the coordination of the atoms.
        self.classify_coordination()

        # Get the atomic masses.
        self.get_masses()

        # Get the geometry classes and constraints
        self.define_TDgraph()

        # Get the priorities of the atoms.
        self.calculate_priorities()

        # Add the constraints.
        self.add_double_bond_constraints()

        self.add_all_ring_constraints()

        self.add_allene_constraints()

        # Define the constraints for the single bonds.
        self.get_single_bond_repulsion()

        self.convert_constraint()

        # Idealize the geometry.
        self.idealize()

        Printer(self.n_atoms, 0, self.idealized_geometry, self.atoms, os.path.join(self.debug_path, self.optfilename +".opt"), update="w").print()


    def convert_constraint(self):

        self.bonds = np.asfortranarray([[bond[0]+1, bond[1]+1] for bond in self.bonds]).transpose()

        self.ideal_bonds = np.asfortranarray(self.ideal_bonds)

        self.angles = np.asfortranarray([[angle[0]+1, angle[1]+1, angle[2]+1] for angle in self.angles]).transpose()

        self.ideal_angles = np.asfortranarray([angle*np.pi/180.0 for angle in self.ideal_angles])

        self.dihedrals = np.asfortranarray([[dihedral[0]+1, dihedral[1]+1, dihedral[2]+1, dihedral[3]+1] for dihedral in self.dihedrals]).transpose()

        self.ideal_dihedrals = np.asfortranarray([dihedral*np.pi/180.0 for dihedral in self.ideal_dihedrals])

        self.repulsion = np.asfortranarray([[repulsion[0]+1, repulsion[1]+1] for repulsion in self.repulsion]).transpose()

        self.charges = np.asfortranarray(self.charges)

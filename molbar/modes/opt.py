from molbar.graph.tdgraph import TDGraph
from molbar.idealization.idealization import Idealization
from molbar.fragmentation.types.allene import AlleneFragment
from molbar.fragmentation.types.rings import RingFragment
from molbar.fragmentation.types.double_bonds import DoubleBondFragment
from molbar.properties.priorities import Priorities
from molbar.helper.printer import Printer
import numpy as np
import os 
import shutil

class FullOpt(TDGraph, Priorities, RingFragment,DoubleBondFragment, AlleneFragment, Idealization):

    def __init__(self, file, constraints) -> None:

        self.file = file

        self.optfilename = os.path.splitext(os.path.basename(self.file))[0]

        self.bonds = constraints["bonds"]

        self.angles = constraints["angles"]

        self.dihedrals = constraints["dihedrals"]

        self.ideal_bonds = constraints["ideal_bonds"]

        self.ideal_angles = constraints["ideal_angles"]

        self.ideal_dihedrals = constraints["ideal_dihedrals"]

        self.debug_path = os.path.dirname(self.file)

        TDGraph.__init__(self)

        Priorities.__init__(self)

        self.get_single_bond_repulsion()

        self.fragment_indices = []

        DoubleBondFragment.__init__(self)

        AlleneFragment.__init__(self)

        RingFragment.__init__(self)

        self.convert_constraint()

        Idealization.__init__(self, True, get_index = False)

        self.start()

        self.idealized_geometry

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

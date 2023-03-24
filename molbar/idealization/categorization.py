import os
import json
from molbar.idealization.fragment_cat import FragmentCat


class Categorization(FragmentCat):

    def __init__(self) -> None:

        FragmentCat.__init__(self)

        pathfile = os.path.dirname(os.path.realpath(__file__))

        self.enantiomeric_indices = []

        self.diastereomeric_indices = []

        self.convergence_types = []

        self.final_energies = []

        self.fragment_bonds = []

        self.fragment_angles = []
        
        self.fragment_dihedrals = []

        self.fragment_repulsion = []

        self.categorize_fragments()


    def categorize_fragments(self):

        for i, core_atoms in enumerate(self.fragment_indices):

            self.categorize_fragment(i, core_atoms)

            

 
import os
import json
from molbar.idealization.fragment_cat import FragmentCat


class Categorization(FragmentCat):

    def __init__(self) -> None:

        pathfile = os.path.dirname(os.path.realpath(__file__))

        with open(os.path.join(pathfile, "..", "data", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        self.enantiomeric_indices = []

        self.diastereomeric_indices = []

        self.convergence_types = []

        self.final_energies = []

        self.fragment_bonds = []

        self.fragment_angles = []
        
        self.fragment_dihedrals = []

        self.categorize_fragments()


    def categorize_fragments(self):

        for i, core_atoms in enumerate(self.fragment_indices):

            FragmentCat.__init__(self, i, core_atoms)

 
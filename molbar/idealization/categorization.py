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

        self.fragment_repulsion = []

        self.categorize_fragments()

        self.del_categorization()

    
    def del_categorization(self):

        del self.covalent_radii

        del self.ith_fragment

        del self.core_atoms

        del self.constrained_angles

        del self.constrained_dihedrals


    def categorize_fragments(self):

        FragmentCat.__init__(self)

        for i, core_atoms in enumerate(self.fragment_indices):

            self.categorize_fragment(i, core_atoms)

            

 
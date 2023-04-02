import numpy as np
import json
import os
from molbar.indices.relative_conf import RelativeConfIndex
from molbar.helper.vector import Vector

class VSEPR(RelativeConfIndex):

    def classify_vsepr_geometries(self):
        """
        Classifies local geometries of all atoms in the molecule.
        """
        # Load diastereomeric index for ideal geometries
        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'diastereomeric_index.json')) as json_file:

            self.indices = json.load(json_file)
        # Classify local geometries
        self.geometry_classes = [self.detect_geometry(i) for i in range(self.n_atoms)]

        # Delete diastereomeric index
        del self.indices

        del self.n_core_atoms

    def find_best_fit(self, classes: str):
        """
        Finds the most resembling ideal local geometry class for one atom.

        Args:
            classes (str): geometry classes to choose from

        Returns:
            str: best fitting geometry class
        """

        # Calculate deviations from ideal local geometries
        deviations = {key: np.abs(self.indices[key]-self.index) for key in classes}

        # Return geometry class with smallest deviation
        return min(deviations, key=deviations.get)


    def detect_geometry(self, atom) -> str:
        """
         Identifies the most resembling ideal local geometry class for one atom.

        Returns:
            str: most resembling ideal local geometry class
        """

        local_atoms = [atom] + self.graph[atom]

        local_n_atoms = len(local_atoms)

        local_geometry = self.geometry[local_atoms]

        local_geometry = np.stack([Vector(local_geometry[[i,0]]).unit_vector() if i != 0 else np.zeros(3) for i in range(local_n_atoms)])

        self.n_core_atoms = 1

        self.index = self.get_relconf_index(local_geometry, charges=[1]*local_n_atoms, n_core_atoms=1, integer=False)

        if local_n_atoms == 1:

            return "dot"

        elif local_n_atoms == 2:

            return "linear_cn1"
        
        elif (local_n_atoms == 3) & (self.check_atom_in_ring(atom) == False) & (self.check_atom_in_double_bond(atom) == False):

            return "linear_cn2"

        elif (local_n_atoms == 3) & (self.check_atom_in_ring(atom) == False) & (self.check_atom_in_double_bond(atom) == True):

            return self.find_best_fit(["linear_cn2", "bent"])
        
        elif (local_n_atoms == 3) & (self.check_atom_in_ring(atom) == True):

            return "bent"

        elif (local_n_atoms == 4) & (self.atoms[atom] != "N") & (self.atoms[atom] != "C"):

            return self.find_best_fit(["trigonal_planar", "trigonal_pyramidal", "t_shaped"])

        elif (local_n_atoms == 4) & (self.atoms[atom] == "C"):

            return "trigonal_planar"

        elif (local_n_atoms == 4) & (self.atoms[atom] == "N"):

            return "trigonal_planar"
        
        elif (local_n_atoms == 5)  & (self.atoms[atom] == "C"):

            return "tetrahedral"

        elif (local_n_atoms == 5)  & (self.atoms[atom] != "C"):

            return self.find_best_fit(["tetrahedral", "square_planar", "seesaw"])

        elif (local_n_atoms == 6):

            return self.find_best_fit(["trigonal_bipyramidal", "square_pyramidal"])

        elif (local_n_atoms == 7):

            return "octahedral"

        elif (local_n_atoms == 8):

            return "pentagonal_bipyramidal"




        







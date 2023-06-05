import numpy as np
from ase import Atoms
from dscribe.descriptors import SOAP
from molbar.helper.vector import Vector
from molbar.data.parameter import Parameter

class VSEPR:

    def classify_vsepr_geometries(self):
        """
        Classifies local geometries of all atoms in the molecule.
        """

        
        self.ideal_soaps = Parameter().get_ideal_soap()

        # Classify local geometries
        self.geometry_classes = [self.detect_geometry(i) for i in range(self.n_atoms)]

        # Delete diastereomeric index
        del self.ideal_soaps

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
        deviations = {key: np.linalg.norm((self.ideal_soaps[key]-self.index)) for key in classes}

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

        self.index = self.get_soap(local_geometry, local_n_atoms)

        if local_n_atoms == 1:

            return "dot"

        elif local_n_atoms == 2:

            return "linear_cn1"
        
        elif (local_n_atoms == 3):

            return self.find_best_fit(["linear_cn2", "bent"])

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
        
        elif (local_n_atoms == 9):

            return "square_antiprismatic"
        
        else:
            
            return "unknown"
        
    def get_soap(self, local_geometry, local_n_atoms):
        
        local_atoms = ["C"] + ["H"]*(local_n_atoms-1)

        soap = SOAP(
        species=["C", "H"],
        periodic=False,
        r_cut=3.0,
        n_max=2,
        l_max=1,
        )

        ase_atoms = Atoms("".join(local_atoms), positions=local_geometry)

        return soap.create(ase_atoms, centers=[0])




        







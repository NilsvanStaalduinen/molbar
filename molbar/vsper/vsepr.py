import numpy as np
import os
import json
from ase import Atoms
from molbar.helper.vector import Vector
from dscribe.descriptors import SOAP


class VSEPR:
    """
    A class to detect the VSEPR geometry of a atomic fragment.

    Args:
        
    Methods:
        detect_geometry(): Identifies the most resembling ideal local geometry class for one atom.

    """

    def __init__(self) -> None:
        """
        Constructs all the necassary attributes for the VSEPR object. 

        Args:
            fragment_geometry (np.ndarray): cartesian coordinates of the fragment atoms

        """

        with open(os.path.join(os.path.dirname(__file__), "..", 'data', 'ideal_geometries','soap_ideal_geometry.json')) as json_file:

            self.ideal_soap = json.load(json_file)

        self.geometry_classes = [self.detect_geometry(i) for i in range(self.n_atoms)] 

        self.del_vsepr_variables()

    def del_vsepr_variables(self):

        del self.ideal_soap

    def rescale_bonds(self, local_geometry, local_n_atoms):
        """
        Sets bond length of geometry to 1 Angstrom but keeps angles and dihedral the same. 

        Returns:
            np.ndarray: cartesian coordinates of molecule with all bond lenght to 1 Angstrom
        """
        return np.stack([Vector(local_geometry[[i,0]]).unit_vector() if i != 0 else np.zeros(3) for i in range(local_n_atoms)])


    def detect_geometry(self, atom) -> str:
        """
         Identifies the most resembling ideal local geometry class for one atom.

        Returns:
            str: most resembling ideal local geometry class
        """

        adjacent_atoms = self.graph[atom]

        local_n_atoms = len(adjacent_atoms) + 1 

        if (self.atoms[atom] == "N") & (len(adjacent_atoms) == 3) & (all([self.check_atom_in_ring(adjacent_atom) for adjacent_atom in adjacent_atoms]) == False):

            return "trigonal_planar"

        elif (len(adjacent_atoms) == 2) & (self.check_atom_in_ring(atom) == False) & (self.check_atom_in_multibond(atom) == False):

            return "linear_cn2"

        elif local_n_atoms > 1:

            local_atoms = [atom] + adjacent_atoms

            local_geometry = self.geometry[local_atoms]

            element_dummies = ["H"] * len(local_geometry)

            element_dummies[0] = "C"

            soap_desc = SOAP(species=["C", "H"], rcut=2,
                             nmax=5, lmax=4, crossover=False)

            rescaled_geometry = self.rescale_bonds(local_geometry, local_n_atoms)
        
            molecule = Atoms("".join(element_dummies), rescaled_geometry)

            soap = soap_desc.create(molecule, positions=[0])[0]

            comparison_to_soaps = {key: Vector([soap, self.ideal_soap[key]["soap"]]).calculate_distance(
            ) for key in self.ideal_soap if int(len(self.ideal_soap[key]["geometry"])/3) == local_n_atoms}

            if len(comparison_to_soaps) > 0:

                best_fit = min(comparison_to_soaps,
                               key=comparison_to_soaps.get)

                return best_fit.replace(".xyz", "")

            else:
                return "None"

        else:
            return "dot"

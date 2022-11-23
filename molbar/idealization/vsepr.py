import numpy as np
import os
import json
from molbar2.helper.xyz import Geometry_in_XYZ
from molbar2.helper.vector import Vector
from ase import Atoms
from dscribe.descriptors import SOAP


class VSEPR:

    """
    A class to detect the VSEPR geometry of a atomic fragment.

    Args:
        
    Methods:
        detect_geometry(): Identifies the most resembling ideal local geometry class for one atom.

    """

    def __init__(self, natoms: int, geometry: np.ndarray, cn_matrix: np.ndarray) -> None:
        """
        Constructs all the necassary attributes for the VSEPR object. 

        Args:
            fragment_geometry (np.ndarray): cartesian coordinates of the fragment atoms
        """

        self._natoms = natoms

        self._geometry = geometry

        self.cn_matrix = cn_matrix

        self.graph = {i: [x[0] for x in np.argwhere(cn_matrix[i] == 1)] for i in range(natoms)}

        self._natoms = len(self._geometry)

        self.geometry_classes = np.array([self.detect_geometry(i) for i in range(self._natoms)]) 

    def detect_geometry(self, atom) -> str:
        """
         Identifies the most resembling ideal local geometry class for one atom.

        Returns:
            str: most resembling ideal local geometry class
        """

        adjacent_atoms = self.graph[atom]

        fragment_natoms = len(adjacent_atoms) + 1 

        if fragment_natoms > 1:

            fragment_geometry = self._geometry[np.concatenate([[atom], adjacent_atoms])]

            element_dummies = ["H"] * len(fragment_geometry)

            element_dummies[0] = "C"

            soap_desc = SOAP(species=["C", "H"], rcut=2,
                             nmax=5, lmax=4, crossover=False)

            with open(os.path.join(os.path.dirname(__file__), 'ideal_geometries', 'soap_ideal_geometry.json')) as json_file:

                ideal_soap = json.load(json_file)

            rescaled_geometry = Geometry_in_XYZ(
                fragment_geometry, element_dummies).rescale_bonds()

            molecule = Atoms("".join(element_dummies), rescaled_geometry)

            soap = soap_desc.create(molecule, positions=[0])[0]

            comparison_to_soaps = {key: Vector([soap, ideal_soap[key]["soap"]]).calculate_distance(
            ) for key in ideal_soap if int(len(ideal_soap[key]["geometry"])/3) == fragment_natoms}

            if len(comparison_to_soaps) > 0:

                best_fit = min(comparison_to_soaps,
                               key=comparison_to_soaps.get)

                return best_fit.replace(".xyz", "")

            else:
                return "None"

        else:
            return "dot"
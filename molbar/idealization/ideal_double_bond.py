import os
import json
import numpy as np
from molbar.helper.zmatrix import Geometry_in_ZMatrix
from molbar.helper.xyz import Geometry_in_XYZ
from molbar.helper.vector import Vector
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import itertools

minor_group_length = {
 'bent': 0,
 'epoxide': 0,
 'linear_cn1': 0,
 'linear_cn2': 0,
 'octahedral': 0,
 'pentagonal_bipyramidal': 2,
 'seesaw': 2,
 'square_planar': 0,
 'square_pyramidal': 4,
 't_shaped': 2,
 'tetrahedral': 0,
 'trigonal_planar': 0,
 'trigonal_pyramidal': 0,
 'trigonal_bipyramidal': 2
}

class Ideal_Double_Bond:
    """
    A class to idealize a local molecular object according to VSEPR.

    Methods:
    order_geometry(): Reordering the geometry input so that subsequent vectors are linearly independent.
            Reordering list of priorities as well as list of elements in the same order. -> tuple  
    idealize_geometry(): Transforms the input geometry to a geometry with ideal angles and dihedrals. -> np.ndarray
    cost_cuntion(acutal_dihedral_combination, comparison): Calculates the cost function as the absolute difference between a given actual and and a given ideal angle/dihedral combination.
    

    """

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray, atomic_indices: list, graph: dict, geometry_classes: list) -> None:
        """
        Constructs all the necassary attributes for the local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

        Args:
            n_atoms (int): number of atoms in the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray): cartesian coordinates of the molecule
            geometry_class (str): geometry class (one of those from the VSEPR-model) of local molecule
            rank (list): priorities of substituents around center atom (more or less according to IUPAC) 

        """

        with open(os.path.join(os.path.dirname(__file__), "..", "data", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        self._natoms = n_atoms

        self._geometry = geometry

        self._atomic_indices = atomic_indices
        
        self._graph = graph
             
        self._atoms = atoms

        self._geometry_classes = geometry_classes

        self.ideal_geometry = self.idealize_geometry()

        #print(self._natoms)
        #print("")
        
        #for j in range(self._natoms):

        #    print('{:<4s}\t{:>11.5f}\t{:>11.5f}\t{:>11.5f}'.format(self._atoms[j], self.ideal_geometry[j][0], self.ideal_geometry[j][1], self.ideal_geometry[j][2]))

        R, _ = Rotation.align_vectors(self._geometry, self.ideal_geometry)

        rotated_ideal_geometry = R.apply(self.ideal_geometry)

        self.shifted_rotated_ideal_geometry = rotated_ideal_geometry + self._geometry[0] - rotated_ideal_geometry[0]
        

    def return_values(self) -> tuple:

        return self.shifted_rotated_ideal_geometry


    def idealize_geometry(self) -> np.ndarray:
        """
        Transforms the input geometry to a geometry with ideal angles and dihedrals.

        Returns:
            np.ndarray: idealized geometry as cartesian coordinates
        """

        from molbar.idealization.zmatrix_db import ZsortDB

        idealized_geometry = ZsortDB(self._natoms, self._atoms, self._geometry, self._atomic_indices, self._graph, self._geometry_classes).return_ideal_geometry()

        return idealized_geometry 

            
      


        

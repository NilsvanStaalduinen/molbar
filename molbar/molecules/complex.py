import numpy as np
from molbar.coordinates.vector import Vector


class Complex:
    """

    Methods:

    """

    def __init__(self, n_atoms: int, atoms: np.ndarray, geometry: np.ndarray) -> None:
        """
        Constructs all the necassary attributes for the local molecular object that is a conglomerate of neighbouring atoms around a central atom. 

        Args:
            n_atoms (int): number of atoms in the molecule
            atoms (np.ndarray): chemical elements of the atoms in the molecule
            geometry (np.ndarray): cartesian coordinates of the molecule

        """

        self.natoms = n_atoms

        self.complex_geometry = geometry 
             
        self.atoms = atoms

        self.measure_ligand_angles()


    def measure_ligand_angles(self):

        all_angles = []

        all_pairs = []

        for i in range(1,self.natoms):

            for j in range(1,self.natoms):

                if j > i:

                    angle = Vector(self.complex_geometry[[i,0,j]]).calculate_angle()

                    all_angles.append(angle)

                    all_pairs.append((i,j))

        print(all_angles, all_pairs)



    
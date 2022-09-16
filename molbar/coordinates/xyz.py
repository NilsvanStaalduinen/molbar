#!/Users/nilsvanstaalduinen/molbar/venv/bin/python3
import numpy as np
from molbar.coordinates.vector import Vector

class Geometry_in_XYZ:

    """
    Class to represent any molecule in xyz format.

    Args:
            _geometry (np.ndarray): cartesian coordinates of the molecule
            _elements (np.ndarray): chemical elements of the atoms in the molecule
            _n_atoms (int): number of atoms in the molecule

    Methods:

            calc_distance_matrix(self): Calculates the distance matrix for a given geometry.
            write_zmatrix(): Transforms the input geometry to a z-matrix
            write_xyz_file(file_name: str): Writes .xyz file from input geometry in cartesian coordinates.
            rescale_bonds(): Sets bond length of geometry to 1 Angstrom but keeps angles and dihedral the same. 

    """

    def __init__(self, geometry: np.ndarray, elements: np.ndarray, geometry_class = "") -> None:
        """
        Constructs all the necassary attributes for the Geometry_in_XYZ object. 

        Args:
            geometry (np.ndarray): cartesian coordinates of the molecule
            elements (np.ndarray): chemical elements of the atoms in the molecule
            n_atoms (int): number of atoms in the molecule
        """
    
        self._geometry = geometry

        self._elements = elements

        self._n_atoms = len(elements)

        self._geometry_class = geometry_class

    def calc_distance_matrix(self) -> np.ndarray:
        """
        Calculates the distance matrix for a given geometry.

        Returns:
            np.ndarray: matrix represanting the distances between two atoms
        """

        matrix = np.zeros((self._n_atoms, self._n_atoms))

        for i in range(self._n_atoms):

            for j in range(self._n_atoms):

                if i < j:

                    matrix[i][j] = Vector(
                        self._geometry[[i,j]]).calculate_distance()

        return matrix + matrix.T - np.diag((matrix.diagonal()))

    def write_zmatrix(self) -> tuple:
        """
        Transforms the input geometry to a z-matrix

        Returns:
            list: list of elements in the order zmatrix
            list: bond lengths to center atom
            list: atomic index for bonding atom
            list: angles to atoms in angle_index
            list: atomic index to calculate the angle for
            list: angles to atoms in dihedral index
            list: atomic index to calculate the dihedral for
        """
        distances = []
        distance_index = []
        angles = []
        angles_index = []
        dihedral_angle = []
        dihedral_angle_index = []

        distance_matrix = self.calc_distance_matrix()

        for i in range(1, self._n_atoms):

            distances.append(distance_matrix[0][i])

            distance_index.append(1)

            if i >= 2:

                if self._geometry_class not in ["octahedral", "square_planar"]:

                    angles.append(Vector(
                        self._geometry[[i,0,1]]).calculate_angle())

                    angles_index.append(2)

                else:

                    angles.append(Vector(
                        self._geometry[[i,0, i-1]]).calculate_angle())

                    angles_index.append(i)

                if i >= 3:

                    if self._geometry_class not in ["octahedral", "square_planar"]:

                        dihedral_angle.append(Vector(
                                self._geometry[[i,0,1,2]]).calculate_dihedral())

                        dihedral_angle_index.append(3)

                    else:

                        dihedral_angle.append(Vector(
                                                 self._geometry[[i,0,i-1,i-2]]).calculate_dihedral())

                        dihedral_angle_index.append(i-1)


        return distances, distance_index, angles, angles_index, dihedral_angle, dihedral_angle_index

    def write_xyz_file(self, file_name: str) -> None:
        """
        Writes .xyz file from input geometry in cartesian coordinates.

        Args:
            file_name (str): file name
        """

        geometry_string = [[str(coordinate) for coordinate in coordinates]
                           for coordinates in self._geometry]

        geometry_lines = [element + " \t  " + " \t ".join(
            coordinates) for coordinates, element in zip(geometry_string, self._elements)]

        new_file = str(self._n_atoms) + " \n " + \
            " \n" + " \n".join(geometry_lines)

        with open(file_name, "w") as file:

            file.write(new_file)

    def rescale_bonds(self) -> np.ndarray:
        """
        Sets bond length of geometry to 1 Angstrom but keeps angles and dihedral the same. 

        Returns:
            np.ndarray: cartesian coordinates of molecule with all bond lenght to 1 Angstrom
        """
        return np.stack([Vector(self._geometry[[i,0]]).unit_vector() if i != 0 else np.zeros(3) for i in range(self._n_atoms)])

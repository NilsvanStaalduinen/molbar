import numpy as np
import sys

class Vector:
    """
    A class to represent a set of vectors.

    Args:
        _i (np.ndarray): first vector
        _j (np.ndarray): second vector
        _k (np.ndarray, optional): third vector. Defaults to None.
        _l (np.ndarray, optional): fourth vector. Defaults to None.

    Methods:

        unit_vector(): Calculates unit vector between two vectors.
        calculate_distance(): Calculates distance between two vectors i and j.
        calculate_angle(): Calculates the angle between three vectors i, j and k.
        calculate_dihedral(): Calculates the dihedral between four vectors i, j, k and l.
    """

    def __init__(self, i: np.ndarray, j: np.ndarray, k=None, l=None) -> None:
        """
        Constructs all the necassary attributes for the Vector object. 

        Args:
            i (np.ndarray): first vector
            j (np.ndarray): second vector
            k (np.ndarray, optional): third vector. Defaults to None.
            l (np.ndarray, optional): fourth vector. Defaults to None.

        """

        self._i = i

        self._j = j

        self._k = k

        self._l = l

    def distance_vector(self) -> np.ndarray:
        """
        Calculates distance vector between two vectors. 

        Returns:
            distance vector (np.ndarray):  distance vector between the i and j vector

        """

        v = self._i - self._j

        return v

    def unit_vector(self) -> np.ndarray:
        """
        Calculates unit vector between two vectors. 

        Returns:
            unit vector (np.ndarray):  unit vector between the i and j vector


        """



        v = self._i - self._j

        norm = np.linalg.norm(v)

        if norm > 0:

            return v / norm
            
        else:

            return np.zeros(3)



    def calculate_distance(self) -> float:
        """
        Calculates distance between two vectors i and j.  

        Returns:
            distance (float): distance between the i and j vector

        """

        v = self._i - self._j

        return np.linalg.norm(v)

    def calculate_angle(self) -> float:
        """
        Calculates the angle between three vectors i, j and k.  

        Returns:
            distance (float): angle between the i,j and k vector
        """

        r_ij = self._i - self._j

        r_kj = self._k - self._j

        cos_theta = np.dot(r_ij, r_kj)

        sin_theta = np.linalg.norm(np.cross(r_ij, r_kj))

        theta = np.arctan2(sin_theta, cos_theta)

        return 180.0 * theta / np.pi

    def calculate_dihedral(self) -> float:
        """
        Calculates the dihedral between four vectors i, j, k and l.  

        Returns:
            float: dihedral between i, j, k and l vector
        """

        r_ji = self._j - self._i

        r_kj = self._k - self._j

        r_lk = self._l - self._k

        v1 = np.cross(r_ji, r_kj)

        norm_v1 = np.linalg.norm(v1)

        if norm_v1 > 0:

            v1 = v1 / norm_v1

        else:

            v1 = np.zeros(3)

        v2 = np.cross(r_lk, r_kj)

        norm_v2 = np.linalg.norm(v2)

        if norm_v2 > 0:

            v2 = v2 / norm_v2

        else:

            v2 = np.zeros(3)


        v3 = np.cross(v1, r_kj)

        norm_v3 = np.linalg.norm(r_kj)

        if norm_v3 > 0:

            v3 = v3 / norm_v3

        else:

            v3 = np.zeros(3)

        v4 = np.dot(v1, v2)

        v5 = np.dot(v3, v2)

        phi = np.arctan2(v5, v4)

        phi = -180.0 - 180.0 * phi / np.pi

        if (phi <= -180.0):

            phi = phi + 360.0

        return phi

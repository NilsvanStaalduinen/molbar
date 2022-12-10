import numpy as np


class Geometry_in_ZMatrix:
    """
    Class to represent any molecule in zmatrix format.

    Args:
        _elements (list): list of elements in the order zmatrix
        _n_atoms (int): number of atoms in geomtry.
        _distances(list): bond lengths to center atom
        _distances_index (list): atomic index for bonding atom
        _angles (list): angles to atoms in angle_index
        _angle_index(list): atomic index to calculate the angle for
        _dihedral(list): dihedrals to atoms in dihedral index
        _dihedral index(list): atomic index to calculate the dihedral for

    Method:
        write_xyz(): Transforms a z matrix to a cartesian coordinates.

    """

    def __init__(self, elements: list, distances_index: list, distances: list,  angles_index: list, angles: list, dihedral_index: list, dihedrals: list) -> None:
        """
        Constructs all the necassary attributes for the Geometry_in_ZMatrix object.

        Args:
            elements (list): list of elements in the order zmatrix
            distances(list): bond lengths to center atom
            distances_index (list): atomic index for bonding atom
            angles (list): angles to atoms in angle_index
            angle_index(list): atomic index to calculate the angle for
            dihedral(list): dihedrals to atoms in dihedral index
            dihedral index(list): atomic index to calculate the dihedral for
        """

        self._elements = elements

        self._n_atoms = len(elements)

        self._distances_index = distances_index

        self._distances = distances

        self._angles_index = angles_index

        self._angles = angles

        self._dihedral_index = dihedral_index

        self._dihedrals = dihedrals

    def write_xyz(self):
        """
        Transforms a z matrix to a cartesian coordinates.

        Returns:
            np.ndarray: cartesian coordinates of a molecule
        """

        geometry = np.zeros((self._n_atoms, 3))

        for i in range(1, self._n_atoms):

            if i == 1:

                geometry[1] += [self._distances[0], 0, 0]

            if i == 2:

                r_i = self._distances[1]

                theta_ijk = self._angles[0] * np.pi / 180.0

                x_i = r_i * np.cos(theta_ijk)

                y_i = r_i * np.sin(theta_ijk)

                v_k = geometry[1]

                if v_k[0] < 0:

                    x_i = - x_i
                    y_i = - y_i

                geometry[2] += [x_i, y_i, 0.0]

            if i >= 3:

                r_i = self._distances[i-1]

                theta_ijk = self._angles[i-2] * np.pi / 180.0

                phi_ijkl = self._dihedrals[i-3] * np.pi / 180.0

                sin_theta = np.sin(theta_ijk)

                cos_theta = np.cos(theta_ijk)

                sin_phi = np.sin(phi_ijkl)

                cos_phi = np.cos(phi_ijkl)

                x_i = r_i * cos_theta

                y_i = r_i * cos_phi * sin_theta

                z_i = r_i * sin_phi * sin_theta

                k = self._angles_index[i-2] - 1

                l = self._dihedral_index[i-3] - 1

                v_l = geometry[l]  # a

                v_k = geometry[k]  # b

                v_j = geometry[0]  # c

                v_kl = v_k - v_l  # ab = b - a

                v_jk = v_j - v_k  # bc = c - b

                v_jk = v_jk / np.linalg.norm(v_jk)  # bc

                n_jkkl = np.cross(v_kl, v_jk)  # nv

                n_jkkl = n_jkkl / np.linalg.norm(n_jkkl)  # nv

                n_lkl = np.cross(n_jkkl, v_jk)  # ncbc =cross( nv, bc)

                new_x = v_j[0] - v_jk[0] * x_i + \
                    n_lkl[0] * y_i + n_jkkl[0] * z_i

                new_y = v_j[1] - v_jk[1] * x_i + \
                    n_lkl[1] * y_i + n_jkkl[1] * z_i

                new_z = v_j[2] - v_jk[2] * x_i + \
                    n_lkl[2] * y_i + n_jkkl[2] * z_i

                geometry[i] += [new_x, new_y, new_z]

        return geometry

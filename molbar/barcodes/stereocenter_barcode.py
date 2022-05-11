import numpy as np
from stereoisomerism.chirality import Chirality
from molecules.molecule import Molecule

# Nuclear charge Z for each element
Z = {'X': 0, 'H': 1, 'D': 1, 'He': 2,
     'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
     'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
     'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
     'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I':  53, 'Xe': 54,
     'Cs': 55, 'Ba': 56,
     'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
     'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86,
     'Fr': 87, 'Ra': 88,
     'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103,
     'Rf': 104, 'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110, 'Rg': 110, 'Cn': 111, 'Nh': 112, 'Fl': 113, 'Mc': 114, 'Lv': 115, 'Ts': 116, 'Og': 117}


class Stereocenter(Chirality):
    """
    Class that represents stereocenter chirality, class-based inheritance from Chirality object.

    Args:
        _indices (list): indices for stereocenters

    """

    def __init__(self, stereocenter_molecule: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Stereocenter object.

        Args:
            stereocenter_molecule (Molecule): molecule to detect stereocenters for.
        """

        super().__init__(stereocenter_molecule)

        chiral_indices = np.array([self.calculate_stereocenter_chirality(
            i) for i in range(stereocenter_molecule.n_atoms)])

        index_of_atoms = [i for i in range(
            stereocenter_molecule.n_atoms) if chiral_indices[i] != 0]

        self.info = (chiral_indices, index_of_atoms)

    def calculate_stereocenter_chirality(self, i) -> int:
        """
        Calculates the chirality index for a given atom in a molecule.

        Args:
            i (int): atomic index

        Returns:
            int: stereocenter index, 0 (achiral), 1 or -1 (chiral)
        """

        bonded_to_ith_atom = self._chiral_molecule.graph[i]

        filtered_atomic_indices = np.append([i], bonded_to_ith_atom)

        try:
            local_geometry = self._chiral_molecule.geometry[filtered_atomic_indices]

            local_elements = self._chiral_molecule.elements[filtered_atomic_indices]

        except:

            return

        if ((self._chiral_molecule.atom_in_ring_for_double_bond(i) == True) & (self._chiral_molecule.atom_in_ring_for_double_bond(i) <= 10) & (len(bonded_to_ith_atom) == 3)) | ((Z[self._chiral_molecule.elements[i]] <= 10) & (len(bonded_to_ith_atom) == 4)) | (Z[self._chiral_molecule.elements[i]] > 10):

            local_natoms = len(local_elements)

            rank = self.rank_bonded_groups([i], bonded_to_ith_atom)

            if len(rank) == len(set(rank)):

                local_molecule = Molecule(
                    local_geometry, local_elements, local_natoms)

                best_geometry_fit = local_molecule.detect_geometry()

                if best_geometry_fit == "trigonal_pyramidal":

                    ideal_geometry = local_molecule.idealize_geometry(
                        best_geometry_fit, rank)

                    local_molecule.geometry = ideal_geometry[1:]

                    return local_molecule.calc_spat_product_three(rank)

                elif best_geometry_fit == "tetrahedral":

                    ideal_geometry = local_molecule.idealize_geometry(
                        best_geometry_fit, rank)

                    local_molecule.geometry = ideal_geometry[1:]

                    return local_molecule.calc_spat_product_four(rank)

                else:
                    return 0
            else:
                return 0

        else:

            return 0

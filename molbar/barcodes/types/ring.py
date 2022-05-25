from molecules.molecule import Molecule
from barcodes.prioritisation.mass_spheres import MassSpheres
import numpy as np
from geometrical_object.vector import Vector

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

 
class Ring:

    def __init__(self, isomer: Molecule) -> None:

        self._isomer = isomer
        
        chirality_indices = []

        for ring in self._isomer.rings:

            for ring_atom, G in zip(ring, self.cis_trans_isomer(ring)):

                if G != 0:

                    chirality_indices.append([ring_atom, int(G)])

        self.chirality_indices = chirality_indices



    def identify_potential_ring_atoms(self, ring):

        potential_atoms = []

        for i in ring:

            ith_adjacent_atoms = [atom for atom in self._isomer.graph[i] if self._isomer.atom_in_specific_ring(atom, ring) == False]

            if len(ith_adjacent_atoms) == 2:

                ith_rank = MassSpheres(self._isomer, [i], ith_adjacent_atoms).rank

                if (len(ith_rank) == len(set(ith_rank))):

                    potential_atoms.append([i, ith_adjacent_atoms, ith_rank])

        return potential_atoms

    def determine_relative_configuration(self, ith_ring_atom, jth_ring_atom):

            i = ith_ring_atom[0]

            ith_adjacent_atoms = ith_ring_atom[1]

            ith_rank = ith_ring_atom[2]

            j = jth_ring_atom[0]

            jth_adjacent_atoms = jth_ring_atom[1]

            jth_rank = jth_ring_atom[2]

            higher_ith_substituent = ith_adjacent_atoms[np.argmax(ith_rank)]

            lower_ith_substituent = ith_adjacent_atoms[np.argmin(ith_rank)]

            higher_jth_substituent = jth_adjacent_atoms[np.argmax(jth_rank)]

            lower_jth_substituent = jth_adjacent_atoms[np.argmin(jth_rank)]

            dihedral_angle_hh = Vector(self._isomer.geometry[higher_ith_substituent], self._isomer.geometry[i], self._isomer.geometry[j], self._isomer.geometry[higher_jth_substituent]).calculate_dihedral()

            dihedral_angle_hl = Vector(self._isomer.geometry[higher_ith_substituent], self._isomer.geometry[i], self._isomer.geometry[j], self._isomer.geometry[lower_jth_substituent]).calculate_dihedral()
            
            dihedral_angle_lh = Vector(self._isomer.geometry[lower_ith_substituent], self._isomer.geometry[i], self._isomer.geometry[j], self._isomer.geometry[higher_jth_substituent]).calculate_dihedral()

            dihedral_angle_ll = Vector(self._isomer.geometry[lower_ith_substituent], self._isomer.geometry[i], self._isomer.geometry[j], self._isomer.geometry[lower_jth_substituent]).calculate_dihedral()

            deviations = 180-np.abs([dihedral_angle_hh, dihedral_angle_hl, dihedral_angle_lh, dihedral_angle_ll])

            argmin_deviations = np.argmin(deviations)

            if argmin_deviations == 0:

                return -1

            if argmin_deviations == 1:

                return 1

            if argmin_deviations == 2:
                
                return 1

            if argmin_deviations == 3:

                return -1


    def cis_trans_isomer(self, ring: np.ndarray) -> int:

        G = np.zeros(len(ring))

        potential_ring_atoms = self.identify_potential_ring_atoms(ring)

        if len(potential_ring_atoms) > 1:

            i = potential_ring_atoms[0][0]

            G[ring.index(i)] = 1

            while len(potential_ring_atoms) > 1:

                i = potential_ring_atoms[0][0]

                j = potential_ring_atoms[1][0]

                configuration = self.determine_relative_configuration(potential_ring_atoms[0], potential_ring_atoms[1])

                if configuration == 1:

                    if G[ring.index(i)] == 1:

                        G[ring.index(j)] = 1

                    if G[ring.index(i)] == -1:

                        G[ring.index(j)] = -1

                else:

                    if G[ring.index(i)] == 1:

                        G[ring.index(j)] = -1

                    if G[ring.index(i)] == -1:

                        G[ring.index(j)] = 1

                potential_ring_atoms.pop(0)


            if len(np.where(G == 1)[0]) < len(np.where(G == -1)[0]):

                return -G

            elif len(np.where(G == 1)[0]) == len(np.where(G == -1)[0]):

                priorities = MassSpheres(self._isomer, [], ring).rank

                values, arg, counts = np.unique(priorities, return_counts=True, return_index=True)

                for _ in range(len(values)):

                    argmax = np.argmax(values)

                    if counts[argmax] == 1:

                        if G[arg[argmax]] == -1:

                            return -G

                        elif G[arg[argmax]] == 1:

                            return G

                        else:
                            values[argmax] = -1

                    else:

                        values[argmax] = -1

                return G

            return G

        return G



        
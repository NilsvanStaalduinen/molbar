import numpy as np
from stereoisomerism.chirality import Chirality
from molecules.molecule import Molecule


class CisTransRing(Chirality):
    """
    Class that represents cis/trans chirality for a ring, class-based inheritance from Chirality object.

    Args:

        _ring (list): atomic indices that form a ring.
        _n_atoms_in_ring: number of atoms in ring.
        _indices (list): indices for cis/trans of double bond.

    

    """   

    def __init__(self, molecule_containing_a_ring: Molecule) -> None:
        """
        Constructs all the necassary attributes for the CisTransRing object. 

        Args:
            molecule_containing_double_bonds (Molecule): molecule with rings to detect cis/trans for.
            _ring (list): atomic indices that form a ring.
            _n_atoms_in_ring: number of atoms in ring.
            _indices (list): indices for cis/trans of double bond
        """        

        super().__init__(molecule_containing_a_ring)

        isomer_indices = np.array([self.calculate_cistrans_ring_chirality(ring) for ring in self._chiral_molecule.rings])

        index_of_atoms = np.array([[i for i in range(len(ring)) if ring[i] != 0] for ring in isomer_indices])

        self.info = (isomer_indices.sum(axis=0), index_of_atoms.flatten())


    def calculate_cistrans_ring_chirality(self, ring) -> list:
        """
        Assigns ring atoms to two groups according to whether their highest-priority substituent is above or below the ring plane.
        Group that has more members get the index 1, the other group -1. 

        Returns:
            list: indices for assigned groups (1 or -1), (n_atoms,) list
        """       

        for i in ring:

            indices = np.zeros(self._chiral_molecule.n_atoms)

            bonded_to_ith = [x for x in self._chiral_molecule.graph[i] if (self._chiral_molecule.atom_in_ring(i, x) == False)]

            for j in ring:

                if j != i:

                    bonded_to_jth = [x for x in self._chiral_molecule.graph[j] if (self._chiral_molecule.atom_in_ring(j, x) == False)]

                    if len(bonded_to_ith) == 2 and len(bonded_to_jth) == 2:

                        index = self.detect_cis_trans([i, j], bonded_to_ith, bonded_to_jth)

                        indices[j] = index[0]


            if 1 in indices or -1 in indices:

                indices[i] = 1

                group1 = [j for j in range(len(indices)) if indices[j] == 1]

                group2 = [j for j in range(len(indices)) if indices[j] == -1]

                new_indices = np.zeros(len(indices))

                if len(group1) >= len(group2):

                    for key in group1:

                        new_indices[key] = 1

                    for key in group2:

                        new_indices[key] = -1

                else:

                    for key in group1:

                        new_indices[key] = -1

                    for key in group2:
                                
                        new_indices[key] = 1

                masses = self.get_ring_masses(ring)

                return new_indices*masses

        return np.zeros(self._chiral_molecule.n_atoms)


    def get_ring_masses(self, ring) -> np.ndarray:
        """
        Calculates the artifical masses for ring atoms.

        Returns:
            np.ndarray: list of mapped masses for ring atoms.
        """              

        masses = np.zeros(self._chiral_molecule.n_atoms)

        ring_summed_mass_spheres = []

        for i in ring:

            bonding_partner = [j for j in self._chiral_molecule.graph[i] if self._chiral_molecule.atom_in_ring(i, j) == False]

            ring_summed_mass_spheres.append(self.rank_bonded_groups([i], bonding_partner, Return_Only_Maximum_Mass_Sphere = True))

        rank_for_ring_groups = self.prioritise_mass_spheres(ring_summed_mass_spheres)
        
        for i, atom_index in zip(range(len(ring)), ring):

            masses[atom_index] = rank_for_ring_groups[i] 

        return masses



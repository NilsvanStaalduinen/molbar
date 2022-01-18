import numpy as np
from stereoisomerism.chirality import Chirality
from molecules.molecule import Molecule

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

        chiral_indices = np.array([self.calculate_stereocenter_chirality(i) for i in range(stereocenter_molecule.n_atoms)])

        index_of_atoms = [i for i in range(stereocenter_molecule.n_atoms) if chiral_indices[i] != 0]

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

        local_geometry = self._chiral_molecule.geometry[filtered_atomic_indices]

        local_elements = self._chiral_molecule.elements[filtered_atomic_indices]

        if local_elements[0] == "C":

            local_natoms = len(local_elements)

            rank = self.rank_bonded_groups([i], bonded_to_ith_atom)

            local_molecule = Molecule(local_geometry, local_elements, local_natoms)
            
            best_geometry_fit = local_molecule.detect_geometry()

            ideal_geometry = local_molecule.idealize_geometry(best_geometry_fit, rank)

            if best_geometry_fit == "trigonal_pyramidal":

                local_molecule.geometry = ideal_geometry
                
                return local_molecule.calculate_chirality_index()
            
            else:
                
                local_molecule.geometry = ideal_geometry[1:]

                local_molecule.n_atoms += -1
                
                return local_molecule.calculate_chirality_index()
        
        else:

            return 0



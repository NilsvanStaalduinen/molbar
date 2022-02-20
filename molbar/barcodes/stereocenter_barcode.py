import numpy as np
from stereoisomerism.chirality import Chirality
from molecules.molecule import Molecule
from geometrical_object.xyz import Geometry_in_XYZ


atomic_charges_in_pse = {

        "H": 1, "D": 1, "He": 2, 
        "Li": 3,"Be": 4,"B": 5,"C": 6,"N": 7,"O": 8,"F": 9,"Ne": 10,
        "Na": 11,"Mg": 12, "Al": 13, "Si": 14,"P": 15,"S": 16,"Cl": 17,"Ar": 18, 
        "K": 19, "Ca": 20, "Br": 35 , "I": 53
        
        }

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

        Possible_Chiral = False

        if atomic_charges_in_pse[local_elements[0]] < 10 and len(bonded_to_ith_atom) == 4:

            Possible_Chiral = True

        if atomic_charges_in_pse[local_elements[0]] >= 10 and len(bonded_to_ith_atom) == 4:

            Possible_Chiral = True

        if Possible_Chiral == True:

            local_natoms = len(local_elements)

            rank = self.rank_bonded_groups([i], bonded_to_ith_atom)

            if len(rank) == len(set(rank)):

                local_molecule = Molecule(local_geometry, local_elements, local_natoms)
                    
                best_geometry_fit = local_molecule.detect_geometry()

                if best_geometry_fit == "trigonal_pyramidal":

                    ideal_geometry = local_molecule.idealize_geometry(best_geometry_fit, rank)

                    local_molecule.geometry = ideal_geometry

                    return local_molecule.calc_spat_product(rank)
                    #return local_molecule.calculate_chirality_index()
                    
                elif best_geometry_fit == "tetrahedral":

                    ideal_geometry = local_molecule.idealize_geometry(best_geometry_fit, rank)
                        
                    local_molecule.geometry = ideal_geometry[1:]
                
                    local_molecule.n_atoms += -1

                    G =  local_molecule.calc_spat_product(rank)

                    if i == 7:

                        print(G)

                
                    return G
                    #return local_molecule.calculate_chirality_index()
                else:
                    return 0
            else:
                return 0
        
        else:

            return 0



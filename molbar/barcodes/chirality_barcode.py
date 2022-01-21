import numpy as np
from .cistrans_db_barcode import CisTransDoubleBond
from .stereocenter_barcode import Stereocenter
from .cistransring_barcode import CisTransRing
from molecules.molecule import Molecule
from molecules.molecular_graph import MolecularGraph
from stereoisomerism.chirality import Chirality
from geometrical_object.rank import Rank
import timeit

np.set_printoptions(threshold=np.inf)

class Chirality_Barcode:
    """
    Class 
    Args:
        _chiral_molecule (Molecule): chiral molecule to calculate barcode for.
        _chirality (Chirality): chirality class for molecule.
        _graph_distance_matrix (np.ndarray): distance matrix
        _stereocenter_barcode (list): stereocenter barcode
        _cistrans_ring_barcode (list): cis/trans barcode for ring systems
        _cistrans_double_bond_barcode (list): cis/trans barcode for double bonds

    Methods:
        calc_barcode(indices: list): Constructs the matrix for the chirality barcode and calculates the eigenvalues.
        get_artifical_masses(indices_of_atoms: list) : Calculates the artifical masses for atoms based on ranking mass spheres.

    """    

    def __init__(self, chiral_molecule: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Chirality_Barcode object.

        Args:
            chiral_molecule (Molecule): Molecule object for molecule to calculate the barcode for.
        """
        self._chiral_molecule = chiral_molecule

        self._chirality = Chirality(chiral_molecule)

        self._graph_distance_matrix = MolecularGraph(self._chiral_molecule.graph).calc_graph_distance_matrix()

        stereocenter_infos = Stereocenter(chiral_molecule).info

        starttime = timeit.default_timer()

        self.stereocenter_barcode = self.calc_barcode(stereocenter_infos[0], stereocenter_infos[1])

        #print("Calculating stereocenter barcode takes:", timeit.default_timer() - starttime)
              
        cistrans_ring_infos = CisTransRing(chiral_molecule).info

        print(cistrans_ring_infos)

        starttime = timeit.default_timer()
        
        self.cistrans_ring_barcode = self.calc_barcode(cistrans_ring_infos[0], cistrans_ring_infos[1])

        #print("Calculating cis/trans barcode takes:", timeit.default_timer() - starttime)

        cistrans_double_bond_infos = CisTransDoubleBond(chiral_molecule).info

        starttime = timeit.default_timer()

        self.cistrans_double_bond_barcode = self.calc_barcode(cistrans_double_bond_infos[0], cistrans_double_bond_infos[1])

        #print("Calculating double bond barcode takes:", timeit.default_timer() - starttime)
        

    def calc_barcode(self, indices: np.ndarray, atoms: np.ndarray) -> list:
        """
        Constructs the matrix for the chirality barcode and calculates the eigenvalues.

        Args:
            indices (list): stereocenter or cis/trans indidces for each atom.
            atoms (list): atomic indices, where chirality index is non-zero.

        Returns:
            list: barcode as list
        """

        all_zeros = not indices.any()
    
        if all_zeros == False:

            n_atoms_for_barcode = len(atoms)

            indices_with_masses = indices[atoms]*self.get_artifical_masses(atoms)

            diagonal_barcode_matrix = np.diag(indices_with_masses)

            non_diag_barcode_matrix = np.zeros((n_atoms_for_barcode, n_atoms_for_barcode))

            non_diag_barcode_matrix[:, :] = indices_with_masses

            non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

            barcode_matrix = np.multiply(non_diag_barcode_matrix, self._graph_distance_matrix[np.ix_(atoms, atoms)])+diagonal_barcode_matrix

            return np.array([int(np.round(x)) for x in np.linalg.eigh(barcode_matrix)[0]])

        else:
            return np.array([])

    def get_artifical_masses(self, indices_of_atoms: list) -> np.ndarray:
        """
        Calculates the artifical masses for atoms based on ranking mass spheres.

        Returns:
            np.ndarray: list of mapped masses.
        """ 

        summed_mass_spheres = self._chirality.get_summed_mass_spheres(MolecularGraph(self._chiral_molecule.graph), indices_of_atoms)

        masses = self._chirality.prioritise_mass_spheres(summed_mass_spheres)

        return masses


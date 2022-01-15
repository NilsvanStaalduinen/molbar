import numpy as np
from .cistrans_db_barcode import CisTransDoubleBond
from .stereocenter_barcode import Stereocenter
from .cistransring_barcode import CisTransRing
from molecules.molecule import Molecule
from molecules.molecular_graph import MolecularGraph

np.set_printoptions(threshold=np.inf)

class Chirality_Barcode:
    """
    Class 
    Args:
        _n_atoms (int): number of atoms in molecule
        _graph (dict): graph represenating the molecule
        _graph_distance_matrix (np.ndarray): distance matrix
        _stereocenter_barcode (list): stereocenter barcode
        _cistrans_ring_barcode (list): cis/trans barcode for ring systems
        _cistrans_double_bond_barcode (list): cis/trans barcode for double bonds

    Methods:
        calc_barcode(indices: list): Constructs the matrix for the chirality barcode and calculates the eigenvalues.

    """    

    def __init__(self, chiral_molecule: Molecule) -> None:
        """
        Constructs all the necassary attributes for the Chirality_Barcode object.

        Args:
            chiral_molecule (Molecule): Molecule object for molecule to calculate the barcode for.
        """        

        self._n_atoms = chiral_molecule.n_atoms

        self._graph = chiral_molecule.as_graph()

        self._graph_distance_matrix = MolecularGraph(self._graph).calc_graph_distance_matrix()

        stereocenter_info = Stereocenter(chiral_molecule).info

        self.stereocenter_barcode = self.calc_barcode(stereocenter_info[0], stereocenter_info[1])
              
        cistrans_ring_infos = CisTransRing(chiral_molecule).info 

        self.cistrans_ring_barcode = self.calc_barcode(cistrans_ring_infos[0], cistrans_ring_infos[1])

        cistrans_double_bond_infos = CisTransDoubleBond(chiral_molecule).info

        self.cistrans_double_bond_barcode = self.calc_barcode(cistrans_double_bond_infos[0], cistrans_double_bond_infos[1])
        

    def calc_barcode(self, indices: np.ndarray, atoms: np.ndarray) -> list:
        """
        Constructs the matrix for the chirality barcode and calculates the eigenvalues.

        Args:
            indices (list): stereocenter or cis/trans indidces for each atom.

        Returns:
            list: barcode as list
        """

        if isinstance(indices, np.ndarray):

            n_atoms_for_barcode = len(atoms)

            diagonal_barcode_matrix = np.diag(indices[atoms])

            non_diag_barcode_matrix = np.zeros((n_atoms_for_barcode, n_atoms_for_barcode))

            non_diag_barcode_matrix[:, :] = indices[atoms]

            non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

            barcode_matrix = np.multiply(non_diag_barcode_matrix, self._graph_distance_matrix[np.ix_(atoms, atoms)])+diagonal_barcode_matrix

            print(barcode_matrix)

            return np.array([int(np.round(x)) for x in np.linalg.eigh(barcode_matrix)[0]])

        else:
            return np.array([])        

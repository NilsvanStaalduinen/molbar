import numpy as np
from .cistrans_db_barcode import CisTransDoubleBond
from .stereocenter_barcode import Stereocenter
from .cistransring_barcode import CisTransRing
from molecules.molecule import Molecule
from molecules.molecular_graph import MolecularGraph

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

        stereocenter_indices = [Stereocenter(chiral_molecule, i).indices for i in range(self._n_atoms)]

        self.stereocenter_barcode = self.calc_barcode(stereocenter_indices)
              
        cistrans_ring_indices = [CisTransRing(chiral_molecule, ring).indices for ring in chiral_molecule.rings]

        cis_trans_ring_barcode_matrix = [self.calc_barcode(indices) for indices in cistrans_ring_indices]

        self.cistrans_ring_barcode = np.sort(np.array(cis_trans_ring_barcode_matrix).flatten())

        cistrans_double_bond_indices = [CisTransDoubleBond(chiral_molecule, double_bond).indices for double_bond in chiral_molecule.double_bonds]

        cis_trans_ring_barcode_matrix = [self.calc_barcode(indices) for indices in cistrans_double_bond_indices]

        self.cistrans_double_bond_barcode = np.sort(np.array(cis_trans_ring_barcode_matrix).flatten())

        


    def calc_barcode(self, indices: list) -> list:
        """
        Constructs the matrix for the chirality barcode and calculates the eigenvalues.

        Args:
            indices (list): stereocenter or cis/trans indidces for each atom.

        Returns:
            list: barcode as list
        """        

        non_diag_barcode_matrix = np.zeros((self._n_atoms, self._n_atoms))

        non_diag_barcode_matrix[:,:] = indices

        non_diag_barcode_matrix = np.multiply(non_diag_barcode_matrix, non_diag_barcode_matrix.transpose())

        barcode_matrix = np.multiply(non_diag_barcode_matrix, self._graph_distance_matrix)

        np.fill_diagonal(barcode_matrix, indices)
        
        filtered_matrix = barcode_matrix[~np.all(barcode_matrix == 0, axis=1)]

        filtered_matrix = filtered_matrix[:, ~np.all(filtered_matrix == 0, axis=0)]

        return np.array([int(np.round(x)) for x in np.linalg.eigh(filtered_matrix)[0]])
        
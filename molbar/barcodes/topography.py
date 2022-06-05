import numpy as np
from barcodes.types.double_bond import Double_Bond
from barcodes.types.ring import Ring
from molecules.molecule import Molecule
from barcodes.types.atomic_center import Atomic_Center
from barcodes.prioritisation.mass_spheres import MassSpheres
from scipy.stats import rankdata

class Topography:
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

    def __init__(self, stereoisomer: Molecule, type="stereocenter") -> None:
        """
        Constructs all the necassary attributes for the Chirality_Barcode object.

        Args:
            chiral_molecule (Molecule): Molecule object for molecule to calculate the barcode for.
        """
        self._stereoisomer = stereoisomer

        self.type = type

        if (self.type == "stereocenter") |  (self.type == "double_bond"):
        
            if (self.type == "stereocenter"):

                isomeric_type = Atomic_Center(stereoisomer)

            if self.type == "double_bond":

                isomeric_type = Double_Bond(self._stereoisomer)

            self._chirality_indices = np.array([idx[1] for idx in isomeric_type.chirality_indices])

            self._atomic_indices = np.array([idx[0] for idx in isomeric_type.chirality_indices])

            self.n_atomic_center = len(self._chirality_indices)

            self.spectrum = self.calc_barcode()

        elif self.type == "ring":

            spectra = []

            for ring in self._stereoisomer.rings:

                isomeric_type = Ring(self._stereoisomer, ring)

                self._chirality_indices = np.array([idx[1] for idx in isomeric_type.chirality_indices])

                self._atomic_indices = np.array([idx[0] for idx in isomeric_type.chirality_indices])

                self.n_atomic_center = len(self._chirality_indices)

                spectra.append(self.calc_barcode())

            self.spectrum = sorted([eps for ring_spectrum in spectra for eps in ring_spectrum])

        self.barcode = " ".join([str(eps) for eps in self.spectrum])

        
    def calc_barcode(self) -> list:
        """
        Constructs the matrix for the chirality barcode and calculates the eigenvalues.

        Args:
            indices (list): stereocenter or cis/trans indidces for each atom.
            atoms (list): atomic indices, where chirality index is non-zero.

        Returns:
            list: barcode as list
        """
    
        if self.n_atomic_center > 0:

            if self.type == "double_bond":

                pre_priorities = MassSpheres(self._stereoisomer, [], self._atomic_indices.flatten()).rank
                
                mean_priorities = np.mean(pre_priorities.reshape((-1,2)), axis=1)

                priorities = rankdata(mean_priorities, method="min")
                
                pre_distances = self._stereoisomer.distances[np.ix_(self._atomic_indices.flatten(), self._atomic_indices.flatten())]

                block_matrices = pre_distances.reshape(pre_distances.shape[0]//2, 2, pre_distances.shape[1]//2, 2).swapaxes(1, 2).reshape(-1, 2, 2)

                minimum_in_block_matrices = np.array([matrix.min() for matrix in block_matrices]) + 1

                distances = np.array(minimum_in_block_matrices.reshape(len(self._chirality_indices), len(self._chirality_indices)))

                np.fill_diagonal(distances, 0)

            else:

                priorities = MassSpheres(self._stereoisomer, [], self._atomic_indices).rank

                distances = self._stereoisomer.distances[np.ix_(self._atomic_indices, self._atomic_indices)]

            diagonal = self._chirality_indices*priorities

            #print(self._atomic_indices+1, diagonal)

            diagonal_barcode_matrix = np.diag(diagonal)

            non_diag_barcode_matrix = np.zeros((self.n_atomic_center, self.n_atomic_center))

            non_diag_barcode_matrix[:, :] = diagonal

            non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

            barcode_matrix = np.multiply(non_diag_barcode_matrix, distances)+diagonal_barcode_matrix

            spectrum = [int(np.round(np.round(eps,2))) for eps in np.linalg.eigh(barcode_matrix)[0]]

            return spectrum

        else:

            return []




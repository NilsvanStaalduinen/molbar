import numpy as np
from molbar.barcodes.types.double_bond import Double_Bond
from molbar.barcodes.types.ring import Ring
from molbar.molecules.molecule import Molecule
from molbar.barcodes.types.stereocenter import Stereocenter
from molbar.barcodes.types.isomeric_center import Isomeric_Center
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

    def __init__(self, stereoisomer: Molecule, type="stereocenter", verbose=False) -> None:
        """
        Constructs all the necassary attributes for the Chirality_Barcode object.

        Args:
            chiral_molecule (Molecule): Molecule object for molecule to calculate the barcode for.
        """
        self._stereoisomer = stereoisomer

        self.type = type

        self.verbose = verbose

        if (self.type == "stereocenter") |  (self.type == "double_bond") | (self.type == "isomeric_center"):
        
            if (self.type == "stereocenter"):

                isomeric_type = Stereocenter(stereoisomer, verbose)

            if self.type == "double_bond":

                isomeric_type = Double_Bond(self._stereoisomer, verbose)

            if self.type == "isomeric_center":

                isomeric_type = Isomeric_Center(self._stereoisomer, verbose)

            self._chirality_indices = np.array([idx[1] for idx in isomeric_type.chirality_indices])

            self._atomic_indices = np.array([idx[0] for idx in isomeric_type.chirality_indices])

            self.n_atomic_center = len(self._chirality_indices)

            self.spectrum = self.calc_barcode()

            if self.verbose:

                isomeric_type.debug["diagonal"] = {str(self._atomic_indices[i]+1): str(self.diagonal[i]) for i in range(len(self._atomic_indices))}

                self.debug = isomeric_type.debug

        elif self.type == "ring":

            spectra = []

            if verbose:

                self.debug = {}

            for ring in self._stereoisomer.rings:

                isomeric_type = Ring(self._stereoisomer, ring, verbose)

                self._chirality_indices = np.array([idx[1] for idx in isomeric_type.chirality_indices])

                self._atomic_indices = np.array([idx[0] for idx in isomeric_type.chirality_indices])

                self.n_atomic_center = len(self._chirality_indices)

                spectra.append(self.calc_barcode())

                if verbose:
                    
                    isomeric_type.debug["diagonal"] = {str(self._atomic_indices[i]+1): str(self.diagonal[i]) for i in range(len(self._atomic_indices))}

                    self.debug[", ".join([str(atom+1) for atom in ring])] = isomeric_type.debug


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

                pre_rank = self._stereoisomer.priorities[self._atomic_indices.flatten()]

                max_priorities = np.mean(pre_rank.reshape((-1,2)), axis=1)

                priorities = rankdata(max_priorities, method="min", axis=0)

                pre_distances = self._stereoisomer.distances[np.ix_(self._atomic_indices.flatten(), self._atomic_indices.flatten())]

                block_matrices = pre_distances.reshape(pre_distances.shape[0]//2, 2, pre_distances.shape[1]//2, 2).swapaxes(1, 2).reshape(-1, 2, 2)

                minimum_in_block_matrices = np.array([matrix.min() for matrix in block_matrices]) + 1

                distances = np.array(minimum_in_block_matrices.reshape(len(self._chirality_indices), len(self._chirality_indices)))

                np.fill_diagonal(distances, 0)

            else:

                pre_rank = self._stereoisomer.priorities[self._atomic_indices]

                priorities = rankdata(pre_rank, method="min", axis=0)

                #priorities = self._stereoisomer.priorities[self._atomic_indices]

                #priorities = MassSpheres(self._stereoisomer, [], self._atomic_indices).rank

                distances = self._stereoisomer.distances[np.ix_(self._atomic_indices, self._atomic_indices)]

            diagonal = self._chirality_indices*priorities
            
            self.diagonal = diagonal

            diagonal_barcode_matrix = np.diag(diagonal)

            non_diag_barcode_matrix = np.zeros((self.n_atomic_center, self.n_atomic_center))

            non_diag_barcode_matrix[:, :] = diagonal

            non_diag_barcode_matrix = 0.5*(non_diag_barcode_matrix + non_diag_barcode_matrix.transpose())

            barcode_matrix = np.multiply(non_diag_barcode_matrix, distances)+diagonal_barcode_matrix

            spectrum = [int(np.round(np.round(eps,2))) for eps in np.linalg.eigh(barcode_matrix)[0]]

            return spectrum

        else:

            return []




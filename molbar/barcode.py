import numpy as np
import warnings
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography
from molbar.molecules.molecule import Molecule
from molbar.molecules.xyzfile import XYZ
from molbar.exceptions.error import MolBarGenerationError

class Barcode:
    """ Class to generate MolBar for a given molecule.

    Raises:
        MolBarGenerationError:  Exception, when Molbar could not be generated for specific file.

    Methods:
        barcode(): Returns MolBar for given molecule as str. -> str
        spectra(): Return MolBar for given molecule as np.ndarray -> np.ndarray
    """    

    def __init__(self, path = "coord.xyz", geometry = None, atoms = None, gfn_version = 0, verbose = False, parallel=False) -> None:
        """

        Constructs all the necassary attributes for the Barcode object. Either the path to the .xyz file or the geometry and elements as np.ndarray must be specified.

        Args:
            path (str, optional): Path to .xyz-file. Defaults to "coord.xyz".
            geometry (np.ndarray, optional): Optional atomic cartesian coordinates given as np.ndarray (3 x n_atoms) (alternative for specifiying path of .xyz-file, atoms must be specified as well). Defaults to None.
            atoms (np.ndarray, optional): Optional array of atomic symbols given as np.ndarray (n_atoms) (alternative for specifiying path of .xyz-file, geometry must be specified as well). Defaults to None.
            gfn_version (int, optional): GFNn-xtb version used for bond order calculation (n=0,1,2). Defaults to 0 for GFN0-xTB as an EHT-type calculation.
            verbose (bool, optional): If true, debug file is written. Defaults to False.

        Raises:
            MolBarGenerationError: Exception, when Molbar could not be generated for specific file.

        """        

        self._path_to_file = path

        if isinstance(geometry, np.ndarray) == False and isinstance(atoms, np.ndarray) == False:

            n_atoms, geometry, atoms = XYZ(self._path_to_file).read_file()

        else:
            n_atoms = len(atoms)


        try:
            self.molecule = Molecule(self._path_to_file,
                        geometry, atoms, n_atoms, gfn_version, verbose)

            self.topology = Topology(self.molecule)   

            self.topology_barcode = self.topology.barcode

            self.isomeric_center = Topography(self.molecule, type="isomeric_center", verbose=verbose)

            self.isomeric_center_barcode = self.isomeric_center.barcode

            self.atomic_center = Topography(self.molecule, type="stereocenter", verbose=verbose)

            self.atomic_center_barcode = self.atomic_center.barcode

            self.double_bond = Topography(self.molecule, type="double_bond", verbose=verbose)

            self.double_bond_barcode = self.double_bond.barcode

            self.ring = Topography(self.molecule, type="ring", verbose=verbose)

            self.ring_barcode = self.ring.barcode

            if verbose:

                self.debug = self.molecule.debug

                self.debug["isomeric_center"] = self.isomeric_center.debug

                self.debug["stereocenter"] = self.atomic_center.debug

                self.debug["planar"] = self.double_bond.debug

                self.debug["ring"] = self.ring.debug
        
        except:

            if parallel == False:

                raise MolBarGenerationError(self._path_to_file)

            else:

                warnings.warn(f"Warning for molecule {self._path_to_file}:  Failed Molbar Generation.", MolBarGenerationError)

                self.topology_barcode = ""

                self.isomeric_center_barcode = ""

                self.atomic_center_barcode = ""

                self.double_bond_barcode = ""

                self.ring_barcode = ""

                self.debug = {}

        

    def spectra(self) -> np.ndarray:
        """
        Returns MolBar for given molecule as np.ndarray (concatenated spectra). -> np.ndarray

        Returns:
            np.ndarray: concatenated spectra of , encoding the molecular topology and topography.
        """        

        return np.concatenate((self.topology.spectrum, self.isomeric_center.spectrum, self.atomic_center.spectrum, self.double_bond.spectrum, self.ring.spectrum))


    def molbar(self) -> str : 
        """ 
        Returns MolBar for given molecule as str. -> str

        Returns:
            str: MolBar, encoding the molecular topology and topography.
        """        
       
        return f"{self.topology_barcode} | {self.isomeric_center_barcode} | {self.atomic_center_barcode} | {self.double_bond_barcode} | {self.ring_barcode}"

import numpy as np
import os
import shutil
from molbar.idealization.newton_cg import NetwonCG
from molbar.indices.relative_conf import RelativeConfIndex
from molbar.indices.absolute_conf import AbsoluteConfIndex


class Idealization(NetwonCG, RelativeConfIndex, AbsoluteConfIndex):

    def __init__(self, n_atoms=None, geometry=None, atoms=None, masses=None, bonds=None, ideal_bonds=None, 
                 angles=None, ideal_angles=None, dihedrals=None, ideal_dihedrals=None, repulsion=None, charges=None, k_bond=1e6, k_angle=2e3, k_dihedral=2e3, 
                 n_core_atoms=None, write_trj=False, get_index=False, fragment_id=0, debug_path="debug", mkdir_debug_path=True) -> None:
        """
        Initializes instance variables for idealization.

        Parameters
        ----------
        write_trj : bool, optional
            Whether to write trajectory file, by default False
        get_index : bool, optional
            Whether to get relative and absolute configuration indices, by default False

        Returns
        -------
        None
        """
        
        # Set basic parameters

        if not hasattr(self, "n_atoms"):

            self.n_atoms = n_atoms

        if not hasattr(self, "geometry"):
            self.geometry = geometry

        if not hasattr(self, "atoms"):
            self.atoms = atoms

        if not hasattr(self, "masses"):

            self.priorities = masses

        # Set constraints

        if (bonds is not None) & (not hasattr(self, "bonds")):
            
            if (len(bonds) > 0):

                self.bonds = np.asfortranarray([[bond[0] + 1, bond[1] + 1] for bond in bonds]).T

            else:

                self.bonds = np.asfortranarray([])

        if not hasattr(self, "ideal_bonds"):

            self.ideal_bonds = np.asfortranarray(ideal_bonds)

        if (angles is not None) & (not hasattr(self, "angles")):
            
            if (len(angles) > 0):

                self.angles =  np.asfortranarray([[angle[0] + 1, angle[1] + 1, angle[2] +1 ] for angle in angles]).T
            else:
                    
                self.angles = np.asfortranarray([])

        if not hasattr(self, "ideal_angles"):

            self.ideal_angles = np.asfortranarray(ideal_angles)
            

        if (dihedrals is not None) & (not hasattr(self, "dihedrals")):
            
            if (len(dihedrals) > 0):

                self.dihedrals = np.asfortranarray([[dihedral[0] + 1, dihedral[1] + 1, dihedral[2] +1, dihedral[3]+1] for dihedral in angles]).T

            else:
                    
                self.dihedrals = np.asfortranarray([])

        if not hasattr(self, "ideal_dihedrals"):

            self.ideal_dihedrals =  np.asfortranarray(ideal_dihedrals)

        if (repulsion is not None) & (not hasattr(self, "repulsion")):

            if len(repulsion) > 0:

                self.repulsion = np.asfortranarray([[repulsive[0] + 1, repulsive[1] + 1] for repulsive in repulsion]).T
            
            else:
                self.repulsion = np.asfortranarray([])

        if not hasattr(self, "charges"):

            self.charges = np.asfortranarray(charges)

        if (n_core_atoms is None) & (not hasattr(self, "n_core_atoms")):

            self.n_core_atoms = n_atoms

        if not hasattr(self, "fragment_id"):

            self.fragment_id = fragment_id

        if not hasattr(self, "debug_path"):

            self.debug_path = debug_path

        # Initialize instance variables for storing idealization results

        if not hasattr(self, "write_trj"):
            
            self.write_trj = write_trj

        if not hasattr(self, "get_index"):

            self.get_index = get_index

        # Force constants for bond, angle, and dihedral constraints

        self.k_bond = k_bond

        self.k_angle = k_angle

        self.k_dihedral =  k_dihedral

        if mkdir_debug_path:

            if os.path.isdir(self.debug_path):

                    shutil.rmtree(self.debug_path, ignore_errors=True)

            os.mkdir(self.debug_path) 

    def idealize(self):
        """
        Idealizes geometry with force field.

        Returns
        -------
        None
        """

        self.check_parameters()

        # Set Idealization object parameters

        if isinstance(self.fragment_id, int) & (not hasattr(self, "optfilename")):
            
            self.optfilename = str(self.fragment_id + 1)

        # Initialize NetwonCG object
        NetwonCG.__init__(self)
        
        # Run Newton-CG optimization with force field
        self.run_idealization()

        # Get relative and absolute configuration indices if get_index is True
        if self.get_index:

            self.get_indices()

        return self.idealized_geometry

    def check_parameters(self):
        """
        Checks if all necessary parameters are provided for force field initialization.

        Raises:
            ValueError: If any of the necessary parameters are missing.
        """

        necessary_parameters = np.array(["n_atoms", "geometry", "atoms", "priorities", "bonds", "ideal_bonds", "angles", "ideal_angles", "dihedrals", "ideal_dihedrals", "repulsion", "charges"])

        parameters = vars(self)

        checked = np.array([parameters[key] is None for key in necessary_parameters])

        if any(checked):

            raise ValueError("The following parameters are missing for force field initalization: {}".format(necessary_parameters[np.where(checked == True)]))

        if len(self.bonds) > 0:
            if self.bonds.shape[1] != self.ideal_bonds.shape[0]:

                raise ValueError("Bond and ideal bond arrays have different number of columns")
        
        if len(self.angles) > 0:

            if self.angles.shape[1] != self.ideal_angles.shape[0]:

                raise ValueError("Angle and ideal angle arrays have different number of columns")
        
        if len(self.dihedrals) > 0:
            if self.dihedrals.shape[1] != self.ideal_dihedrals.shape[0]:
                    
                raise ValueError("Dihedral and ideal dihedral arrays have different number of columns")
        
        if len(self.repulsion) > 0:
            if self.repulsion.shape[1] != self.charges.shape[0]:

                raise ValueError("Repulsion and charge arrays have different number of columns")
        
    def get_indices(self):
        """
        Gets relative and absolute configuration indices
        """
        # Get relative configuration index (for diastereomers)
        self.relconf_index = self.get_relconf_index(
            self.idealized_geometry, self.priorities, self.n_core_atoms)
        # Get absolute configuration index (for enantiomers)
        self.absconf_index = self.get_absconf_index()

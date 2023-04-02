from molbar.idealization.newton_cg import NetwonCG
from molbar.indices.relative_conf import RelativeConfIndex
from molbar.indices.absolute_conf import AbsoluteConfIndex

class Idealization(NetwonCG, RelativeConfIndex, AbsoluteConfIndex):

    def __init__(self,  write_trj=False, get_index=True) -> None:

        """
        Initializes instance variables for idealization.

        Parameters
        ----------
        write_trj : bool, optional
            Whether to write trajectory file, by default False
        get_index : bool, optional
            Whether to get relative and absolute configuration indices, by default True

        Returns
        -------
        None
        """
        # Initialize instance variables for storing idealization results

        self.write_trj = write_trj

        self.get_index = get_index

        # Force constants for bond, angle, and dihedral constraints

        self.k_bond = 1e6

        self.k_angle = 2e3

        self.k_dihedral = 2e3

    
    def idealize(self):
        """
        Idealizes fragment with force field

        Returns
        -------
        None
        """

        # Initialize NetwonCG object
        NetwonCG.__init__(self)

        # Run Newton-CG optimization with force field
        self.run_idealization()

        # Get relative and absolute configuration indices if get_index is True
        if self.get_index:

            self.get_indices()

    def get_indices(self):
        """
        Gets relative and absolute configuration indices
        """
        # Get relative configuration index (for diastereomers)
        self.relconf_index = self.get_relconf_index(self.idealized_geometry, self.priorities, self.n_core_atoms)
        # Get absolute configuration index (for enantiomers)
        self.absconf_index = self.get_absconf_index()


from molbar.idealization.newton_cg import NetwonCG
from molbar.indices.diastereomeric import DiastereomericIndex
from molbar.indices.enantiomeric import EnantiomericIndex

class Idealization(NetwonCG, DiastereomericIndex, EnantiomericIndex):

    def __init__(self,  debug=False, get_index=True) -> None:

        self.debug = debug

        self.get_index = get_index

        self.k_bond = 1e6

        self.k_angle = 2e3

        self.k_dihedral = 2e3

        self.charge = 1e2

    
    def start(self):

        NetwonCG.__init__(self)

        self.run_idealization()

        if self.get_index:

            self.get_indices()

    def get_indices(self):

        EnantiomericIndex.__init__(self)

        DiastereomericIndex.__init__(self)

        self.diastereomeric_index = self.get_diastereomeric_index(self.idealized_geometry, self.priorities)

        self.enantiomeric_index = self.get_enantiomeric_index()


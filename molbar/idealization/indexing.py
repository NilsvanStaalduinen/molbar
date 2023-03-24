from molbar.idealization.scipy_idealization import ScipyIdealization
from molbar.indices.diastereomeric import DiastereomericIndex
from molbar.indices.enantiomeric import EnantiomericIndex

class Indexing(ScipyIdealization, DiastereomericIndex, EnantiomericIndex):

    def __init__(self, n_atoms, geometry, atoms, n_core_atoms, priorities, bonds, angles, dihedrals, repulsion, file="coord.xyz", fragment_id=0, debug=False, get_index=True) -> None:

        self.file = file
        
        self.debug = debug

        self.fragment_id = fragment_id

        self.debug_path = self.file.replace(".xyz", "")

        self.n_atoms = n_atoms

        self.geometry = geometry

        self.atoms = atoms

        self.n_core_atoms = n_core_atoms

        self.priorities = priorities

        self.bonds = bonds

        self.angles = angles

        self.dihedrals = dihedrals

        self.repulsion = repulsion

        self.k_bond = 1e6

        self.k_angle = 2e3

        self.k_dihedral = 2e3

        self.q2 = 1e2

        ScipyIdealization.__init__(self)

        self.run_idealization()

        if get_index:

            self.get_indices()

    def get_indices(self):

        DiastereomericIndex.__init__(self, self.idealized_geometry, self.priorities)

        self.diastereomeric_index = self.get_diastereomeric_index()

        self.enantiomeric_index = self.get_enantiomeric_index()


from molbar.idealization.idealization import Idealization
from molbar.idealization.indices.diastereomeric import DiastereomericIndex
from molbar.idealization.indices.enantiomeric import EnantiomericIndex

class Indexing(Idealization, DiastereomericIndex, EnantiomericIndex):

    def __init__(self, n_atoms, geometry, atoms, n_core_atoms, priorities, distance_matrix, bonds, angles, dihedrals, file="coord.xyz", fragment_id=0, debug=False) -> None:
        
        self.file = file
        
        self.debug = debug

        self.fragment_id = fragment_id

        self.debug_path = self.file.replace(".xyz", "")

        self.n_atoms = n_atoms

        self.geometry = geometry

        self.atoms = atoms

        self.n_core_atoms = n_core_atoms

        self.priorities = priorities

        self.distance_matrix = distance_matrix

        self.bonds = bonds

        self.angles = angles

        self.dihedrals = dihedrals

        self.run_idealization()

        self.get_indices()

    def get_indices(self):

        self.diastereomeric_index = self.get_diastereomeric_index(integer=True)

        self.enantiomeric_index = self.get_enantiomeric_index()

    

    






    

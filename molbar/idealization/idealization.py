
class Idealization:

    def __init__(self, n_atoms, geometry, atoms, bonds, angles, dihedrals) -> None:
        
        self.n_atoms = n_atoms

        self.geometry = geometry

        self.atoms = atoms

        self.bonds = bonds

        self.angles = angles

        self.dihedrals = dihedrals

        self.idealized_geometry = geometry
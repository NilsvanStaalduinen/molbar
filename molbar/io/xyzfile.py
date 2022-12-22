import re
import numpy as np
from molbar.exceptions.error import XYZNotFound
from molbar.exceptions.error import NotXYZFormat

Z = {'X': 0, 'H': 1, 'D': 1, 'He': 2,
     'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
     'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
     'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
     'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50, 'Sb': 51, 'Te': 52, 'I':  53, 'Xe': 54,
     'Cs': 55, 'Ba': 56,
     'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71,
     'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86,
     'Fr': 87, 'Ra': 88,
     'Ac': 89, 'Th': 90, 'Pa': 91, 'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103,
     'Rf': 104, 'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110, 'Rg': 110, 'Cn': 111, 'Nh': 112, 'Fl': 113, 'Mc': 114, 'Lv': 115, 'Ts': 116, 'Og': 117}


metall_elements = {"Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ha", "Rb",
                   "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
                   "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
                   "Tl", "PB", "Bi", "Po", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf",
                   "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Uut", "Fl", "Lv"}

class XYZ:
    """
    A class to read a xyz file for a molecule. 
    
    Methods:
        read_file(): Reads number of atoms in the molecule and geometry from .xyz file.

    """    

    def __init__(self, file="coord.xyz") -> None:
        """
        Constructs all the necassary attributes for the XYZ object. 

        Args:
            path (str): path to xyz file.
        """        

        self._file = file

        self.read_file()

        self.get_nuclei_charges()

        self.get_metall_indices()

        
    def read_file(self) -> tuple:

        """

        Reads number of atoms in the molecule, cartesian coordinates and present atoms from .xyz file.

        Returns:

            _type_: number of atoms in the molecule (int), cartesian coordinates (np.ndarray) and present atoms (np.ndarray).
        
        Raises:

            OSError: File does not exist.

            ValueError: Input Geometry is not in .xyz format.

        """        

        try:
            
            file = open(self._file, 'r')

        except OSError:

            raise XYZNotFound(self._file)
            
        with file:

            lines = [[element for element in re.sub('\s+',' ',line).split(" ") if element != ""] for line in file.readlines()]
                
        try:
            n_atoms = int(lines[0][0])

            lines_with_cartesian_coordinates = lines[2:n_atoms+2]

            atoms = np.array([line[0] for line in lines_with_cartesian_coordinates])

            geometry = np.array([[float(xyz) for xyz in line[1:]] for line in lines_with_cartesian_coordinates])

        except ValueError:

            raise NotXYZFormat(self._file)

        self.n_atoms = n_atoms
        
        self.geometry = geometry
        
        self.atoms = atoms

    def get_nuclei_charges(self):

        self.nuclei_charges = np.array([Z[atom] for atom in self.atoms if atom != "X"])

    def get_metall_indices(self):

        self.metall_indices = [i for i in range(
            self.n_atoms) if self.atoms[i] in metall_elements]

import re
import numpy as np
from molbar.exceptions.error import FileNotFound, NotXYZFormat, NotCoordFormat, NotMolFormat, NotV2000orV3000Format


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

atomic_masses = {'X': 0, 'H': 1.008, 'D': 2.008, 'He': 4.003, 'Li': 6.941, 'Be': 9.012,
                 'B': 10.811, 'C': 12.011, 'N': 14.007, 'O': 15.999,
                 'F': 18.998, 'Ne': 20.180, 'Na': 22.990, 'Mg': 24.305,
                 'Al': 26.982, 'Si': 28.086, 'P': 30.974, 'S': 32.066,
                 'Cl': 35.453, 'Ar': 39.948, 'K': 39.098, 'Ca': 40.078,
                 'Sc': 44.956, 'Ti': 47.867, 'V': 50.942, 'Cr': 51.996,
                 'Mn': 54.938, 'Fe': 55.845, 'Co': 58.933, 'Ni': 58.693,
                 'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.631,
                 'As': 74.922, 'Se': 78.971, 'Br': 79.904, 'Kr': 84.798,
                 'Rb': 84.468, 'Sr': 87.62, 'Y': 88.906, 'Zr': 91.224,
                 'Nb': 92.906, 'Mo': 95.95, 'Tc': 98.907, 'Ru': 101.07,
                 'Rh': 102.906, 'Pd': 106.42, 'Ag': 107.868, 'Cd': 112.414,
                 'In': 114.818, 'Sn': 118.711, 'Sb': 121.760, 'Te': 126.7,
                 'I': 126.904, 'Xe': 131.294, 'Cs': 132.905, 'Ba': 137.328,
                 'La': 138.905, 'Ce': 140.116, 'Pr': 140.908, 'Nd': 144.243,
                 'Pm': 144.913, 'Sm': 150.36, 'Eu': 151.964, 'Gd': 157.25,
                 'Tb': 158.925, 'Dy': 162.500, 'Ho': 164.930, 'Er': 167.259,
                 'Tm': 168.934, 'Yb': 173.055, 'Lu': 174.967, 'Hf': 178.49,
                 'Ta': 180.948, 'W': 183.84, 'Re': 186.207, 'Os': 190.23,
                 'Ir': 192.217, 'Pt': 195.085, 'Au': 196.967, 'Hg': 200.592,
                 'Tl': 204.383, 'Pb': 207.2, 'Bi': 208.980, 'Po': 208.982,
                 'At': 209.987, 'Rn': 222.081, 'Fr': 223.020, 'Ra': 226.025,
                 'Ac': 227.028, 'Th': 232.038, 'Pa': 231.036, 'U': 238.029, }

class FileReader:
    """
    A class to read a xyz file for a molecule. 

    Methods:
        read_file(): Reads number of atoms in the molecule and geometry from .xyz file.

    """

    def __init__(self, file = None):
        """
        Initializes the FileReader class.
        Args:
            file (str): Path to file.
        """

        if not hasattr(self, 'file'):
        
            self.file = file

    def read_file(self) -> tuple:
        """
        Reads number of atoms in the molecule, cartesian coordinates and present atoms from .xyz file.

        Returns:
            Tuple containing the number of atoms in the molecule (int), cartesian coordinates (np.ndarray) and present atoms (np.ndarray).

        Raises:
            XYZNotFound: If the file does not exist.
            NotXYZFormat: If the input geometry is not in .xyz format.
        """

        if self.file.endswith(".xyz"):
            n_atoms, geometry, atoms = self.read_xyz_file()
        
        elif self.file.endswith(".mol")|self.file.endswith(".sdf"):
            n_atoms, geometry, atoms = self.read_mol_file()

        elif self.file.endswith(".coord") | self.file.endswith(".tmol"):

            n_atoms, geometry, atoms = self.read_coord_file()

        else:  
            raise FileFormatNotSupported(self.file)

        self.n_atoms = n_atoms

        self.geometry = geometry
        
        self.atoms = atoms

    def get_nuclei_charges(self):
        """
        Gets the nuclear charges of the atoms in the molecule.
        """

        self.nuclei_charges = np.array(
            [Z[atom] for atom in self.atoms if atom != "X"])

    def get_metall_indices(self):
        """
        Gets the indices of the metall atoms in the molecule.
        """

        self.metall_indices = [i for i in range(
            self.n_atoms) if self.atoms[i] in metall_elements]

    def get_masses(self):
        """
        Gets the masses of the atoms in the molecule.
        """

        self.masses = np.array([atomic_masses[atom] for atom in self.atoms])


    def read_xyz_file(self):
        try:
            with open(self.file, 'r') as f:
                n_atoms = int(f.readline())
                comment = f.readline().strip()

                atoms, geometry = [], []
                for _ in range(n_atoms):
                    line = f.readline().split()
                    atoms.append(line[0])
                    geometry.append([float(xyz) for xyz in line[1:]])

        except OSError:
            raise FileNotFound(self.file)
            
        except (ValueError, IndexError):
            raise NotXYZFormat(self.file)
            
        return n_atoms, np.array(geometry), np.array(atoms)
    
    def read_mol_file(self):
        try: 
            with open(self.file, 'r') as f:
                for _ in range(3):
                    comment = f.readline().split()
                
                checkline = f.readline()
                if not checkline.endswith('V2000\n') and not checkline.endswith('V3000\n'):
                    raise NotV2000orV3000Format(self.file)
                
                if checkline.endswith('V2000\n'):                
                    line_natoms = checkline.split()

                    n_atoms = int(line_natoms[0])

                    atoms, geometry = [], []
                    for _ in range(n_atoms):
                        line = f.readline().split()
                        geometry.append([float(xyz) for xyz in line[:3]])
                        atoms.append(line[3])
                
                if checkline.endswith('V3000\n'):
                    comment = f.readline()
                    line_natoms = f.readline().split()

                    n_atoms = int(line_natoms[3])

                    begin_atom_line = f.readline()

                    atoms, geometry = [], []
                    for _ in range(n_atoms):
                        line = f.readline().split()
                        atoms.append(line[3])
                        geometry.append([float(xyz) for xyz in line[4:7]])


        except OSError:
            raise FileNotFound(self.file)
            
        except (ValueError, IndexError):
            raise NotMolFormat(self.file)
            
        return n_atoms, np.array(geometry), np.array(atoms)


    def read_molV3000_file(self):
        try:
            with open(self.file, 'r') as f:
                for _ in range(4):
                    comment = f.readline().split()
                
                count_line = f.readline().split

                n_atoms = int(count_line[3])

                begin_atom_line = f.readline()

                atoms, geometry = [], []
                for _ in range(n_atoms):
                    line = f.readline.split()
                    atoms.append(line[3])
                    geometry.append(float(xyz) for xyz in line[4:6])
        
        except OSError:
            raise FileNotFound(self.file)
            
        except (ValueError, IndexError):
            raise NotMolFormat(self.file)
            
        return n_atoms, np.array(geometry), np.array(atoms)
            


    def read_coord_file(self):
        try:
            with open(self.file, 'r') as f:
                lines = f.readlines()

            geometry = []
            atoms = []
            flag = False
            bohr = True

            for line in lines:
                if line.startswith('$end'):
                    break

                if flag:
                    parts = line.split()
                    x, y, z, atom = parts

                    if not bohr:
                        xyz = [float(x), float(y), float(z)]
                    else:
                        xyz = [float(x) * 0.529177, float(y) * 0.529177, float(z) * 0.529177]
                    
                    geometry.append(xyz)
                    atoms.append(atom.capitalize())

                elif line.startswith('$coord'):
                    flag = True
                    if "angs" in line:
                        bohr = False

            if len(geometry) == 0:

                raise NotCoordFormat(self.file)

        except OSError:
            raise FileNotFound(self.file)
        
        except (ValueError, IndexError):
            raise NotCoordFormat(self.file)

        n_atoms = len(atoms)
        
        return n_atoms, np.array(geometry), np.array(atoms)

            
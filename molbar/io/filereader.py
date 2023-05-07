import re
import numpy as np
from molbar.exceptions.error import FileNotFound, NotXYZFormat, NotCoordFormat, NotMolFormat, NotV2000orV3000Format
from molbar.data.parameter import Parameter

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

        self.Parameter = Parameter()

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

        Z = Parameter().get_nuclei_charges()

        self.nuclei_charges = np.array(
            [Z[atom] for atom in self.atoms if atom != "X"])

    def get_metall_indices(self):
        """
        Gets the indices of the metall atoms in the molecule.
        """
        metall_elements = self.get_metall_elements()

        self.metall_indices = [i for i in range(
            self.n_atoms) if self.atoms[i] in metall_elements]

    def get_masses(self):
        """
        Gets the masses of the atoms in the molecule.
        """
        
        atomic_masses = self.Parameter.get_atomic_masses()

        self.masses = np.array([atomic_masses[atom] for atom in self.atoms])


    def read_xyz_file(self):
        """
        Reads number of atoms in the molecule, cartesian coordinates and present atoms from .xyz file.

        Raises:
            FileNotFound: If the file does not exist.
            NotXYZFormat: If the input geometry is not in .xyz format.

        Returns:
            tuple: n_atoms, geometry, atoms
        """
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
        """
        Reads number of atoms in the molecule, cartesian coordinates and present atoms from .mol file.

        Raises:
            NotV2000orV3000Format: If the input geometry is not V2000 nor V3000 .mol format.
            FileNotFound: If the file does not exist.
            NotMolFormat: If the input geometry is not in .mol format in general.

        Returns:
            tuple: n_atoms, geometry, atoms
        """
        try:
            with open(self.file, 'r') as f:

                geometry, atoms = [], []

                comment = [f.readline().split() for _ in range(3)]

                checkline = f.readline()

                if checkline.endswith('V2000\n'):
                    n_atoms = int(checkline.split()[0])

                    for _ in range(n_atoms):
                        line = f.readline().split()
                        geometry.append([float(xyz) for xyz in line[:3]])
                        atoms.append(line[3])

                elif checkline.endswith('V3000\n'):
                    comment = f.readline()
                    n_atoms = int(f.readline().split()[3])
                    begin_atom_line = f.readline()
                    for _ in range(n_atoms):
                        line = f.readline().split()
                        atoms.append(line[3])
                        geometry.append([float(xyz) for xyz in line[4:7]])
                
                else:
                    raise NotV2000orV3000Format(self.file)

        except OSError:
            raise FileNotFound(self.file)

        except (ValueError, IndexError):
            raise NotMolFormat(self.file)

        return n_atoms, np.array(geometry), np.array(atoms)

    def read_coord_file(self):
        """
        Reads number of atoms in the molecule, cartesian coordinates and present atoms from .coord file.

        Raises:
            NotCoordFormat: If the input geometry is not in .coord format.
            FileNotFound: If the file does not exist.

        Returns:
            tuple: n_atoms, geometry, atoms
        """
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
                    
                    if not line.startswith('$'):

                        parts = line.split()

                        x, y, z, atom = parts

                        if not bohr:
                            xyz = [float(x), float(y), float(z)]
                        else:
                            xyz = [float(x) * 0.529177, float(y) * 0.529177, float(z) * 0.529177]
                        
                        geometry.append(xyz)
                        atoms.append(atom.capitalize())
                    else:
                        continue
                    
                elif line.startswith('$coord'):
                    flag = True
                    if "angs" in line:
                        bohr = False

            if len(geometry) == 0:

                raise NotCoordFormat(self.file)

        except OSError:
            raise NotCoordFormat(self.file)
        
        except (ValueError, IndexError):
            raise NotCoordFormat(self.file)

        n_atoms = len(atoms)
        
        return n_atoms, np.array(geometry), np.array(atoms)

            
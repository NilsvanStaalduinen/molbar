import re
import numpy as np
from molbar2.exceptions.error import XYZNotFound
from molbar2.exceptions.error import NotXYZFormat

class XYZ:
    """
    A class to read a xyz file for a molecule. 

    Args:
        _path (str): path to file.
    
    Methods:
        read_file(): Reads number of atoms in the molecule and geometry from .xyz file.

    """    

    def __init__(self, path: str) -> None:
        """
        Constructs all the necassary attributes for the XYZ object. 

        Args:
            path (str): path to xyz file.
        """        

        self._path = path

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
            
            file = open(self._path, 'r')

        except OSError:

            raise XYZNotFound(self._path)
            
        with file:

            lines = [[element for element in re.sub('\s+',' ',line).split(" ") if element != ""] for line in file.readlines()]
                
        try:
            n = int(lines[0][0])

            lines_with_cartesian_coordinates = lines[2:n+2]

            atoms = np.array([line[0] for line in lines_with_cartesian_coordinates])

            geometry = np.array([[float(xyz) for xyz in line[1:]] for line in lines_with_cartesian_coordinates])

        except ValueError:

            raise NotXYZFormat(self._path)

    

        return n, geometry, atoms

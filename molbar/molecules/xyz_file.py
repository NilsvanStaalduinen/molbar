import sys
import re
import numpy as np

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
        Reads number of atoms in the molecule and geometry from .xyz file.

        Returns:
            int: number of atoms in molecule
            np.ndarray: cartesian coordinates of molecule
            np.ndarray: elements of atoms in molecule

        Raises:
            OSError: File does not exist.
            ValueError: Input Geometry is not in .xyz format.
        """        

        try:
            file = open(self._path, 'r')

        except OSError:

            print(f"File {self._path} does not exist!")

            sys.exit()
            
        with file:

            lines = [[element for element in re.sub('\s+',' ',line).split(" ") if element != ""] for line in file.readlines()]
                
            n = int(lines[0][0])
        
        lines_with_cartesian_coordinates = lines[2:]

        try:

            elements = np.array([line[0] for line in lines_with_cartesian_coordinates])

            geometry = np.array([[float(xyz) for xyz in line[1:]] for line in lines_with_cartesian_coordinates])

        except ValueError:

            msg = "Input geometry is not in xyz format."

            print(msg)

            sys.exit()

        return n, geometry, elements

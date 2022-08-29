from dscribe.descriptors import SOAP
from ase.build import molecule
from ase import Atoms
import json
import os
import numpy as np
import re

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

       except:
              pass

       with file:

            lines = [[element for element in re.sub('\s+',' ',line).split(" ") if element != ""] for line in file.readlines()]
                
       try:
            n = int(lines[0][0])

            lines_with_cartesian_coordinates = lines[2:n+2]

            atoms = np.array([line[0] for line in lines_with_cartesian_coordinates])

            geometry = np.array([[float(xyz) for xyz in line[1:]] for line in lines_with_cartesian_coordinates])

       except:
              pass

       return n, geometry, atoms


soap_desc = SOAP(species=[ "C", "H"], rcut=2, nmax=5, lmax=4, crossover=False)

path = "molbar/molecules/ideal_geometries/"

abs_path = os.path.join(os.getcwd(), path)

soap = {}

for f in [f for f in os.listdir(abs_path) if os.path.isfile(os.path.join(abs_path, f))]:

       if f.endswith(".xyz"):

              print(f)

              n_atoms, geometry, elements = XYZ(os.path.join(abs_path, f)).read_file()

              geometry = np.array(geometry)-np.array(geometry[0])

              print(geometry)

              molecule = Atoms("".join(elements), geometry)

              soap[f] = {"geometry": list(geometry.reshape(-1)), "soap":list(soap_desc.create(molecule, positions=[0])[0])}
              

with open(os.path.join(abs_path, "soap_ideal_geometry.json"), "w") as outfile:
       
    json.dump(soap, outfile, indent=2, sort_keys=False)

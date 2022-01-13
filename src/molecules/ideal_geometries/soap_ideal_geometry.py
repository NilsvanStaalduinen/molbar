from dscribe.descriptors import SOAP
from ase.build import molecule
from ase import Atoms
import json
import os
from geometry import read_xyz, convert_xyz
import numpy as np


soap_desc = SOAP(species=[ "C", "H"], rcut=2, nmax=5, lmax=4, crossover=False)


path = "./soap/"

soap = {}

for file in next(os.walk(path))[2]:

       if file.endswith(".xyz"):

              output = read_xyz(os.path.join(path, file))

              geometry, elements = convert_xyz(output[1])

              geometry = np.array(geometry)-np.array(geometry[0])

              molecule = Atoms("".join(elements), geometry)

              soap[file] = {"geometry": list(geometry.reshape(-1)), "soap":list(soap_desc.create(molecule, positions=[0])[0])}
              

with open("soap_ideal_geometry.json", "w") as outfile:
       
    json.dump(soap, outfile, indent=2, sort_keys=False)

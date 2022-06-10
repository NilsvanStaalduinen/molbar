from dscribe.descriptors import SOAP
from ase.build import molecule
from ase import Atoms
import json
import os
from molecules.xyzfile import XYZ
import numpy as np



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

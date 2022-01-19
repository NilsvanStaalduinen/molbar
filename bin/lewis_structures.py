#!/usr/bin/env python3

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from collections import defaultdict
import sys

name = sys.argv[1]

with Chem.SDMolSupplier(name) as suppl:

    molecules = [x for x in suppl if x is not None]
   
for mol in molecules: tmp=AllChem.Compute2DCoords(mol)

for mol in molecules:

    smiles = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)

    print(smiles)

    Draw.MolToFile(mol,name.replace(".sdf", ".png"), options=opt) 

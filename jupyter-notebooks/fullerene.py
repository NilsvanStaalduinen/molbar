
import barcode
import os
import sys



files = []
molecules = []
path = "../data/fullerene/"

for molecule in next(os.walk(path))[1]:
    for enantiomer in ["coord.xyz", "coord_enantiomer.xyz"]:

        bar = barcode.calc_barcode(os.path.join(path, molecule, enantiomer))
        print(bar)

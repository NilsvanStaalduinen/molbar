from molbar.io.filereader import FileReader
from molbar.helper.vector import Vector
from os import listdir
import json
import numpy as np

if __name__ == "__main__":

    files = [file for file in listdir(".") if file.endswith(".xyz")]

    ideal_geometries = {}

    for file in files:

        Reader = FileReader(file)

        Reader.read_file()

        angles = []

        for i in range(1, Reader.n_atoms):

            for j in range(1, Reader.n_atoms):

                if i > j:

                   angles.append(round(Vector(Reader.geometry[[i, 0, j]]).calculate_angle(), 1))

        dihedrals = []

        print(file)

        for i in range(1, Reader.n_atoms):

            for j in range(1, Reader.n_atoms):

                for k in range(1, Reader.n_atoms):

                    if i != j != k:

                        dihedral = round(Vector(Reader.geometry[[i, 0, j, k]]).calculate_dihedral(), 1)

                        if np.abs(dihedral) >= 0.0:

                            if dihedral == -0.0:

                                dihedral = 0.0

                            dihedrals.append(dihedral)
        
        ideal_geometries[file.replace(".xyz", "")] =  {"angles": list(set(angles)), "dihedrals": list(set(dihedrals))}

    with open ("../ideal_geometries.json", "w") as f:

        json.dump(ideal_geometries, f, indent=4)
    
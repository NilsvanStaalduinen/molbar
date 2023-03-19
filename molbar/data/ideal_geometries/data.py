from molbar.io.xyzfile import XYZ
from molbar.indices.diastereomeric import DiastereomericIndex2
from os import listdir
import json

class GeomDetect(XYZ, DiastereomericIndex2):

    def __init__(self, file="coord.xyz") -> None:
        XYZ.__init__(self, file)
        self.priorities = [100.0]*self.n_atoms
        self.n_core_atoms = 1
        DiastereomericIndex2.__init__(self, self.geometry, self.priorities)


def main():
    onlyfiles = [f for f in listdir(".") if f.endswith(".xyz")]
    data = {}

    for file in onlyfiles:

        print(file)

        data[file.replace(".xyz", "")] = GeomDetect(file).get_diastereomeric_index(integer=False)

    with open("diastereomeric_index.json", "w") as output:

        json.dump(data, output, indent=4)


if __name__ == "__main__":

    main()
from pathlib import Path
import os
from molbar.exceptions.error import NotMBFormat

class MergeMB:

    def __init__(self, files) -> None:
        
        self.files = files

        self.merge_files()

    
    def merge_files(self):

        barcodes = [self.read_barcode(file) for file in self.files]

        path = Path(self.files[0])

        directory = path.parent.absolute()

        merged_path = os.path.join(directory, "molbar.csv")

        with open(merged_path, "w") as output:

            for file, barcode in zip(self.files, barcodes):

                molecule = file.replace(".mb", "")

                barcode = barcode.replace("\n", "")

                print(f"{molecule},{barcode}", file=output)

    def read_barcode(self, file):

        with open(file, "r") as f:

            barcode = f.readline()

            if barcode.startswith("MolBar"):

                return barcode

            else:

                raise NotMBFormat(file)



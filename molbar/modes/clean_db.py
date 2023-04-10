from pathlib import Path
import os
import pandas as pd
from molbar.exceptions.error import NotMBFormat

class CleanDB:

    def clean_up(self, files) -> None:
        
        self.files = files

        path = Path(self.files[0])

        self.directory = path.parent.absolute()

        self.molbar_csv = os.path.join(self.directory, "molbar.csv")

        self.unique_csv = os.path.join(self.directory, "unique.csv")

        self.duplicate_csv = os.path.join(self.directory, "duplicates.csv")

        self.merge_files()

        self.remove_duplicates()

        self.df_duplicates.to_csv(self.duplicate_csv)

        self.df_unique.to_csv(self.unique_csv)


    def merge_files(self):

        barcodes = [self.read_barcode(file) for file in self.files]

        with open(self.molbar_csv, "w") as output:

            for file, barcode in zip(self.files, barcodes):

                molecule = file.replace(".mb", "")

                barcode = barcode.replace("\n", "")

                print(f"{molecule},{barcode}", file=output)

    def remove_duplicates(self):

        df = pd.read_csv(self.molbar_csv, names=["file", "molbar"], dtype={"file": str, "molbar": str})

        self.df_unique = df.drop_duplicates(subset=['molbar'])

        grouped_files = df.groupby('molbar').groups

        duplicates = [[[df["file"].iloc[idx] for idx in indices], molbar] for molbar, indices in grouped_files.items() if len(indices) > 2]

        self.df_duplicates = pd.DataFrame(duplicates, columns=["Duplicates", "MolBar"])

        
    def read_barcode(self, file):

        with open(file, "r") as f:

            barcode = f.readline()

            if barcode.startswith("MolBar") | barcode.startswith("TopoBar"):

                return barcode

            else:

                raise NotMBFormat(file)



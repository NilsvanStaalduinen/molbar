from pathlib import Path
import os
import pandas as pd
from molbar.exceptions.error import NotMBFormat

def _clean_up(files: list) -> None:
    """
    Creates molbar.csv (one .csv containing all MolBars), unique.csv (duplicate free .csv) and duplicates.csv (containing duplicates).

    Args:
        files (list): list of files path of .mb files.
    """
    
    path = Path(files[0])

    directory = path.parent.absolute()

    molbar_csv = os.path.join(directory, "molbar.csv")

    unique_csv = os.path.join(directory, "unique.csv")

    duplicate_csv = os.path.join(directory, "duplicates.csv")

    _merge_files(files, molbar_csv)

    df_unique, df_duplicates = _remove_duplicates(molbar_csv)

    df_duplicates.to_csv(duplicate_csv)

    df_unique.to_csv(unique_csv)


def _merge_files(files: list, molbar_csv: str):
    """
    Merges all .mb files to one molbar.csv.
    """

    barcodes = [_read_barcode(file) for file in files]

    with open(molbar_csv, "w") as output:

        for file, barcode in zip(files, barcodes):

            molecule = file.replace(".mb", "")

            barcode = barcode.replace("\n", "")

            print(f"{molecule},{barcode}", file=output)

def _remove_duplicates(molbar_csv: str) -> (pd.DataFrame, pd.DataFrame):
    """
    Removes duplicates from molbar.csv and returns unique.csv and duplicates.csv.
    """

    df = pd.read_csv(molbar_csv, names=["file", "molbar"], dtype={"file": str, "molbar": str})

    df_unique = df.drop_duplicates(subset=['molbar'])

    grouped_files = df.groupby('molbar').groups

    duplicates = [[[df["file"].iloc[idx] for idx in indices], molbar] for molbar, indices in grouped_files.items() if len(indices) > 2]

    df_duplicates = pd.DataFrame(duplicates, columns=["Duplicates", "MolBar"])

    return df_unique, df_duplicates

    
def _read_barcode(file: str):
    """
    Reads barcode from .mb file.
    """

    with open(file, "r") as f:

        barcode = f.readline()

        if barcode.startswith("MolBar") | barcode.startswith("TopoBar"):

            return barcode

        else:

            raise NotMBFormat(file)



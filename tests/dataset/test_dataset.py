import pandas as pd
import os
from molbar.barcode import get_molbar

def clean_up(barcodes) -> None:

    df_molbar = pd.DataFrame(barcodes, columns=["file", "MolBar"])

    df_unique = df_molbar.drop_duplicates("MolBar")

    return df_molbar, len(df_unique)


def analyze_dataset(dataset, refval_dup, refval_perm):

    path0 = f"{dataset}/0/"

    files0 = [os.path.join(path0, file) for file in os.listdir(path0) if file.endswith(".xyz") and file.startswith]

    path1 = f"{dataset}/1/"

    files1 = [os.path.join(path1, file) for file in os.listdir(path1) if file.endswith(".xyz")]

    barcodes0 = get_molbar(files0, threads=8, save=False, progress=True)  

    barcodes1 = get_molbar(files1, threads=8, save=False, progress=True)

    df_molbar0, n_unique_0 = clean_up(barcodes0)

    df_molbar1, n_unique_1 = clean_up(barcodes1)

    df = df_molbar0.merge(df_molbar1, on="file")

    df["failure"] = False

    df.loc[df["MolBar_x"] != df["MolBar_y"], "same"] = True

    n_duplicates0 = len(files0) - n_unique_0

    n_duplicates1 = len(files1) - n_unique_1

    n_failures = df["failure"].sum()

    rel_n_failures = round(n_failures/len(files0)*100, 2)

    print(f"Number of duplicates in first {dataset} dataset:", n_duplicates0)
    print(f"Number of duplicates in second {dataset} dataset:", n_duplicates1)
    print(f"Relative number of permutation failures in the organic dataset: {rel_n_failures} %")

    lower_threshold = refval_dup-0.05*refval_dup

    upper_threshold = refval_dup+0.05*refval_dup

    assert rel_n_failures <= refval_perm, f"Worse permutation invariance perfomance detected for the {dataset} datatset."
    assert n_duplicates0 >= lower_threshold, f"Less duplicates than expected for the {dataset} datatset."
    assert n_duplicates0 <= upper_threshold, f"More duplicates than expected for the {dataset} datatset."


def test_organic_dataset():

    analyze_dataset("tests/dataset/organic", 383, 0.1)

def test_inorganic_dataset():

    analyze_dataset("tests/dataset/inorganic", 2, 0.1)

def test_2D_dataset():

    dataset = "tests/dataset/organic"

    path3D = f"{dataset}/0/"

    files3D = [os.path.join(path3D, file) for file in os.listdir(path3D) if file.endswith(".xyz")]

    path2D = f"{dataset}/0_2d_files/"

    files2D = [os.path.join(path2D, file) for file in os.listdir(path2D) if file.endswith(".mol")]

    barcodes3D = get_molbar(files3D, threads=8, save=False, progress=True)  

    barcodes2D = get_molbar(files2D, threads=8, save=False, progress=True)

    df_molbar3D = pd.DataFrame(barcodes3D, columns=["file", "MolBar3D"])

    df_molbar3D["file"] = df_molbar3D["file"].str.replace(".xyz", "")

    df_molbar2D = pd.DataFrame(barcodes2D, columns=["file", "MolBar2D"])

    df_molbar2D["file"] = df_molbar2D["file"].str.replace(".mol", "")

    df = df_molbar3D.merge(df_molbar2D, on="file")

    df["failure"] = False

    df.loc[df["MolBar2D"] != df["MolBar3D"], "failure"] = True

    n_failures = df["failure"].sum()

    assert n_failures == 0, "2D and 3D MolBars are not identical for some molecules."





    
    


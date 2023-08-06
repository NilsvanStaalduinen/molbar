import os
import pandas as pd
from molbar.barcode import get_molbar

def test_ru_cat():
    
    path0 = "tests/conformer_independence/ru_cat"

    files0 = [os.path.join(path0, file) for file in os.listdir(path0) if file.endswith(".xyz")]

    barcodes = get_molbar(files0, threads=8, save=False, progress=True)

    df_molbar = pd.DataFrame(barcodes, columns=["file", "MolBar"])

    df_unique = df_molbar.drop_duplicates("MolBar")

    assert len(df_unique) == 3, "Insufficient unification of metal complexes."
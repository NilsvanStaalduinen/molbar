#!/usr/bin/env python3

from barcode import calc_barcode
import os
import pandas as pd
import numpy as np
import subprocess
import matplotlib.pyplot as plt
from tqdm import tqdm

def main():

    data = []

    path = os.getcwd()

    for molecule in tqdm(next(os.walk(path))[2]):

        if molecule.endswith(".xyz"):

            process = subprocess.run([ "calculate_rmsd.py", os.path.join(path, molecule),  os.path.join(path, "000.xyz")], capture_output=True, check=True, text=True)

            out = process.stdout

            rmsd = float(out.replace("\n", ""))

            data.append([int(molecule.replace(".xyz", "")), calc_barcode(os.path.join(path, molecule)), rmsd])

    df = pd.DataFrame(data, columns=["Molecule", "Barcode", "RMSD"]).set_index("Molecule")

    df = df.sort_values(by="Molecule")

    df["Deviation"] = np.where(df["Barcode"] == df["Barcode"].iloc[0], 0, 1)

    df["devitation_sum"] = df["Deviation"].cumsum()

    df.to_csv(os.path.join(path, "barcode_deviations.csv"))

    fig, ax1 = plt.subplots(figsize=(12,9))

    color = 'tab:blue'
    ax1.set_xlabel('MD steps', size=16)
    ax1.set_ylabel(r'RMSD [$\AA$]', color=color, size=16)
    ax1.plot(df.index, df["RMSD"], color=color)
    ax1.tick_params(axis='y', labelcolor=color, labelsize=16)
    ax1.tick_params(axis='x',  labelsize=16)
    ax2 = ax1.twinx()  

    color = 'tab:red'
    ax2.set_ylabel('Barcode Deviations', color=color, size=16) 
    ax2.plot(df.index, df["devitation_sum"], color=color)
    ax2.tick_params(axis='y', labelcolor=color, labelsize=16)

    fig.tight_layout() 

    plt.savefig(os.path.join(path, "barcode_deviations.png"))
    plt.show()

if __name__ == "__main__":

    main()
import os
from molbar.molecules.xyzfile import XYZ
from molbar.molecules.bonds import Bonds
import numpy as np
import subprocess
import glob

def test_do_nothing():
    pass

def test_h2_coordination():

    path = os.path.join(os.getcwd(),"tests/cn_h2")

    for file in ["0.2.xyz", "0.5.xyz", "0.7.xyz", "0.74.xyz", "0.9.xyz", "1.0.xyz", "3.0.xyz", "4.0.xyz"]:

        file_path = os.path.join(path, file)

        n_atoms, _, atoms = XYZ(file_path).read_file()

        Bonding = Bonds(file_path, n_atoms, atoms)

        cn = Bonding.cn_matrix[0,1]

        r = float(file.replace(".xyz", ""))

        if r <= 3.0:

            assert cn == 1, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found no bond at r={r})" 

        else: 
            
            assert cn == 0, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found bond at r={r})"

def test_cn_matrix():

    #with open(os.path.join(os.getcwd(),f"tests/molecules/cn_matrix.npy"), 'rb') as f:
    #    cn_matrix = np.load(f)

    cwd = os.getcwd()

    path = os.path.join(cwd,f"tests/conformer_space/")

    os.chdir(path)


    proc = subprocess.Popen("molbar *.xyz -T 6 --omb", shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:

        proc.communicate(timeout=60)

    except subprocess.TimeoutExpired:

        proc.kill()

        proc.communicate()


    info = "0"

    molbar_ref = "-59 -40 -40 -36 -32 -31 -29 -25 -21 -21 -15 -14 -13 -12 -12 -11 -9 -7 -7 -5 -4 -2 -2 -1 -1 -1 -1 -1 -1 2 2 2 2 2 2 2 2 2 2 2 3 4 6 7 9 10 11 14 14 15 16 20 22 24 26 28 34 36 38 40 45 48 49 51 55 57 60 65 67 70 74 76 83 85 94 101 153 | -33 -2 0 2 10 17 |  | -4 -1 1 10"

    for mb in glob.glob(os.path.join(path, "*.mb")):

        with open(mb, "r") as file_mb:

            molbar = file_mb.readlines()[0].replace("\n", "")

            if molbar != molbar_ref:

                info = mb.split("/")[-1]

    subprocess.Popen("rm -r *.mb", shell=True)

    assert info == "0", f"Change of Molbar in conformational space in file {info}."  
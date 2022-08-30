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

        if r < 0.75:

            assert cn == 1, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found no bond at r={r})" 

        else: 
            
            assert cn == 0, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found bond at r={r})"

def test_cn_matrix():

    #with open(os.path.join(os.getcwd(),f"tests/molecules/cn_matrix.npy"), 'rb') as f:
    #    cn_matrix = np.load(f)

    cwd = os.getcwd()

    path = os.path.join(os.getcwd(),f"tests/conformer_space/")

    os.chdir(path)

    subprocess.Popen("molbar *.xyz -T 6 --omb", shell=True)

    info = "0"

    molbar_ref = "-59 -40 -40 -36 -32 -31 -29 -25 -21 -21 -15 -14 -13 -12 -12 -11 -9 -7 -7 -5 -4 -2 -2 -1 -1 -1 -1 -1 -1 2 2 2 2 2 2 2 2 2 2 2 3 4 6 7 9 10 11 14 14 15 16 20 22 24 26 28 34 36 38 40 45 48 49 51 55 57 60 65 67 70 74 76 83 85 94 101 153 | -33 -2 0 2 10 17 |  | -4 -1 1 10"

    for mb in glob.glob(os.path.join(path, "*.mb")):

        with open(mb, "r") as file_mb:

            molbar = file_mb.readlines()[0].replace("\n", "")

            if molbar != molbar_ref:

                info = mb.split("/")[-1]

    subprocess.Popen("rm -r *.mb", shell=True)

    assert info == molbar_ref, f"Change of Molbar in conformational space in file {info}."  

    
'''
def test_c2_coordination():

    file = os.path.join(os.getcwd(),"tests/molecules/c2.xyz")

    _, coordinates, atoms = XYZ(file).read_file()

    for r in [0.2, 0.5, 0.7, 0.9, 1.0, 1.3, 1.5, 1.6,1.7,1.8,1.9,3.0, 4.0]:

        coordinates[1,2] = r

        if r < 1.85:

            assert Coordination(coordinates, atoms).coordination(0,1) == 1, "Faulty coordination detection in varying bond length in C-H." 

        else: 
            
            assert Coordination(coordinates, atoms).coordination(0,1) == 0, "Faulty coordination detection in varying bond length in C-H." 

def test_cp_coordination():

    file = os.path.join(os.getcwd(),"tests/molecules/cp.xyz")

    _, coordinates, atoms = XYZ(file).read_file()

    for r in [0.2, 0.5, 0.7, 0.9, 1.0, 1.3, 1.5, 1.6,1.7,1.8,1.9, 1.95, 3.0, 4.0]:

        coordinates[1,2] = r

        if r < 2:

            assert Coordination(coordinates, atoms).coordination(0,1) == 1, "Faulty coordination detection in varying bond length in C-P." 

        else: 
            
            assert Coordination(coordinates, atoms).coordination(0,1) == 0, "Faulty coordination detection in varying bond length in C-P." 


def test_cn_matrix():

    with open(os.path.join(os.getcwd(),f"tests/molecules/cn_matrix.npy"), 'rb') as f:
        cn_matrix = np.load(f)

    for i in range(600,601):

        file = os.path.join(os.getcwd(),f"tests/molecules/conformer_space/{i:03}.xyz")

        _, coordinates, atoms = XYZ(file).read_file()

        np.testing.assert_array_equal(Coordination(coordinates, atoms).calculate_coordination_number_matrix(), cn_matrix, f"Change in coordination number matrix in {file}.")
        

def get_molbar(path_to_file, ref):

    barcode = Barcode(path_to_file, gfn_version=1).molbar()

    assert barcode == ref, f"Change of MolBar in conformational space for file {path_to_file}."


def test_md_simulation():

    path_to_files = os.path.join(os.getcwd(),f"tests/molecules/conformer_space")

    reference = Barcode(path=os.path.join(path_to_files, "000.xyz"), gfn_version=1).molbar()

    Parallel(n_jobs=4)(delayed(get_molbar)(file, reference)
                                     for file in glob.glob(os.path.join(path_to_files, "*.xyz")))


'''

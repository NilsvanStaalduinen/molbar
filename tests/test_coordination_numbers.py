import os
from molbar.molecules.coordination_numbers import Coordination
from molbar.molecules.xyzfile import XYZ
import numpy as np
from molbar.barcode import Barcode
import glob
from joblib import Parallel, delayed

def test_do_nothing():
    pass

def test_h2_coordination():

    file = os.path.join(os.getcwd(),"tests/molecules/h2.xyz")

    _, coordinates, atoms = XYZ(file).read_file()

    for r in [0.2, 0.5, 0.7, 0.74, 0.9, 1.0, 3.0, 4.0]:

        coordinates[1,2] = r

        if r < 0.75:

            assert Coordination(coordinates, atoms).coordination(0,1) == 1, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found no bond at r={r})" 

        else: 
            
            assert Coordination(coordinates, atoms).coordination(0,1) == 0, f"Faulty coordination detection in varying bond length in H-H. (Incorrectly found bond at r={r})" 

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


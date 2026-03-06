import os
from ase.io import read
from molbar.barcode import get_molbar_from_coordinates

def count_steric_bonds_high(path):
    atoms = read(path)
    positions = atoms.get_positions()
    elements = atoms.get_chemical_symbols()
    molbar, data = get_molbar_from_coordinates(positions, elements, return_data=True)
    steric_bonds = data["topological_analysis"]["steric_bonds"]
    if steric_bonds is not None:
        assert len(steric_bonds) == 1, f"Expected steric bonds, found {len(steric_bonds)} in {path}"
    else:
        assert False, f"Expected steric bonds, found none in {path}"

def count_steric_bonds_low(path):
    atoms = read(path)
    positions = atoms.get_positions()
    elements = atoms.get_chemical_symbols()
    molbar, data = get_molbar_from_coordinates(positions, elements, return_data=True)
    steric_bonds = data["topological_analysis"]["steric_bonds"]
    # Steric bonds must be None
    assert steric_bonds is None, f"Expected no steric bonds, found {len(steric_bonds)} in {path}"

def count_steric_bonds_medium(path):
    atoms = read(path)
    positions = atoms.get_positions()
    elements = atoms.get_chemical_symbols()
    molbar, data = get_molbar_from_coordinates(positions, elements, return_data=True)
    steric_bonds = data["topological_analysis"]["steric_bonds"]
    if steric_bonds is not None:
        assert len(steric_bonds) == 1, f"Expected one steric bonds, found {len(steric_bonds)} in {path}"

def test_steric_bonds():
    files = [file for file in os.listdir(os.path.dirname(__file__)) if file.endswith(".xyz")]
    for file in files:
        with open(os.path.join(os.path.dirname(__file__), file), 'r') as f:
            # Read second line for barrier height
            lines = f.readlines()
            barrier_height = float(lines[1].split()[1])
        if barrier_height > 22.0:
            path = os.path.join(os.path.dirname(__file__), file)
            count_steric_bonds_high(path)
        elif barrier_height < 18.0:
            path = os.path.join(os.path.dirname(__file__), file)
            count_steric_bonds_low(path)
        else:
            path = os.path.join(os.path.dirname(__file__), file)
            count_steric_bonds_medium(path)

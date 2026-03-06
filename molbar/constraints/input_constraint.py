"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from molbar.utils.vector import Vector

def _define_double_bond_constraints(mol):
    dihedral_constraints = []
    allowed_geometry_classes = ["trigonal_planar/CN3/eta1-eta1-eta1", "bent/CN2/eta1-eta1", "t_shaped/CN3/eta1-eta1-eta1"]
    for double_bond in np.argwhere(np.triu(mol.bo_matrix)>1):
        if any([set(double_bond).issubset(set(list(ring))) for ring in mol.rings]):
            continue
        elif (mol.geometry_classes[double_bond[0]] not in allowed_geometry_classes) or (mol.geometry_classes[double_bond[1]] not in allowed_geometry_classes):
            continue
        dihedral_constraints += _define_double_bond_constraint(mol, double_bond)    
    mol.dihedral_constraints += dihedral_constraints

def _define_double_bond_constraint(mol, double_bond):
    atom2 = double_bond[0]
    atom3 = double_bond[1]
    dihedral_constraints = []
    first_neighbors = [atom for atom in mol.neighbors[atom2] if atom not in double_bond]
    second_neighbors = [atom for atom in mol.neighbors[atom3] if atom not in double_bond]
    for atom1 in first_neighbors:
        for atom4 in second_neighbors:
            atoms = [atom1, atom2, atom3, atom4]
            if atom1 in mol.metal_atoms:
                continue
            if atom4 in mol.metal_atoms:
                continue
            real_dihedral = Vector(mol.coordinates[atoms]).calculate_dihedral()
            # Calculate the deviation from the all three possible ideal dihedral angles (-180°, 0, 180°)
            deviations = {
                -180.0: np.abs(-180.0 - real_dihedral),
                0.0: np.abs(0.0 - real_dihedral),
                180.0: np.abs(180.0 - real_dihedral),
            }
            ideal_dihedral = min(deviations, key=deviations.get)
            dihedral_constraints.append(
                                {
                                    "nodes": np.array(atoms),
                                    "dihedral": ideal_dihedral*np.pi/180.
                                })
    return dihedral_constraints
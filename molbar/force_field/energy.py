import numpy as np
import os
import json


def core_attraction(geometry, atoms, bonds, fixed_core_atoms, covalent_radii, k=1e3):

    E_att = 0

    for bond in bonds:

        if (bond[0] in fixed_core_atoms) & (bond[1] in fixed_core_atoms):
            
            atom_a = atoms[bond[0]]

            atom_b = atoms[bond[1]]

            d_ideal = covalent_radii[atom_a] + covalent_radii[atom_b]

            E_att += k*(d_ideal-np.linalg.norm(geometry[bond[0]] - geometry[bond[1]]))**2

    return E_att

def adjacent_attraction(geometry, atoms, bonds, fixed_core_atoms, adjacent_atoms, covalent_radii, k=1e3):

    E_att = 0

    for i in adjacent_atoms:

        for j in fixed_core_atoms:

            if i > j:

                ij = [j,i]
            
            else:

                ij = [i,j]

            if ij in bonds:

                atom_a = atoms[i]

                atom_b = atoms[j]

                d_ideal = covalent_radii[atom_a] + covalent_radii[atom_b]

                E_att += k*(d_ideal-np.linalg.norm(geometry[i] - geometry[j]))**2
            
    return E_att

def core_repulsion(geometry, fixed_core_atoms, bonds):

    E_nuc = 0

    for i in fixed_core_atoms:

        for j in fixed_core_atoms:

            if j > i:

                if [i,j] not in bonds:

                    E_nuc += 1/np.linalg.norm(geometry[i] - geometry[j])

    return E_nuc

def adjacent_repulsion(geometry, fixed_core_atoms, adjacent_atoms, bonds):

    E_nuc = 0

    for i in adjacent_atoms:
        
        for j in fixed_core_atoms:

            if i > j:

                ij = [j,i]
            else:

                ij = [i,j]

            if ij not in bonds:

                E_nuc += 1/np.linalg.norm(geometry[i] - geometry[j])


    for i in adjacent_atoms:
        
        for j in adjacent_atoms:

            if j > i:

                if [i,j] not in bonds:

                    E_nuc += 1/np.linalg.norm(geometry[i] - geometry[j])

    return E_nuc


def energy(geometry, atoms, bonds, fixed_core_atoms, adjacent_atoms, covalent_radii, k=1e3, opttype="core"):

    if opttype == "core":

        e_att = core_attraction(geometry, atoms, bonds, fixed_core_atoms, covalent_radii, k)

        e_rep = core_repulsion(geometry, fixed_core_atoms, bonds)

    else:

        e_att = adjacent_attraction(geometry, atoms, bonds, fixed_core_atoms, adjacent_atoms, covalent_radii, k)

        e_rep = adjacent_repulsion(geometry, fixed_core_atoms, adjacent_atoms, bonds)

    return  e_att + e_rep
#!/usr/bin/env python3

import os
import re

def read_xyz(path):

    """
    Reads number of atoms in the molecule and geometry from .xyz file from xtb MD simulation

    path: path to .xyz file 

    Returns: 

    number_of_atoms: number of atoms in the molecule (Type: Int)
    lines: geometry lines of shape [[Element, x, y, z]...] (Type: list, shape = (number_of_atoms, 4))

    """ 
    try:
        with open(os.path.join(path)) as file:
            
            try:
                lines = [[element for element in re.sub('\s+',' ',line).split(" ") if element != ""] for line in file.readlines()]
        
                number_of_atoms = int(lines[0][0])

                return number_of_atoms, lines[2:]

            except TypeError:

                msg = f"{path}  is not in xyz format."
            
    except:

        msg = f"Path to file {path} does not exits."

        print(msg)


def convert_xyz(lines):

    """
    Converts geometry input of shape [[Element, x, y, z]...] to an matrix of cartesian coordinates and list of atoms
    lines: geometry lines of shape [[Element, x, y, z]...]

    Returns: 

    geometry: list of cartesian coordinates of [[x,y,z]...] (Type: list, shape = (number_of_atoms, 3))
    elements: list of atoms in the molecule (Type: list, shape = (number_of_atoms,))

    """ 
    try:

        elements = [line[0] for line in lines]

        geometry = [[float(element) for element in lines[i][1:]] for i in range(len(lines))]
    
    except ValueError:

        msg = "Input geometry is not in xyz format."

        print(msg)

    return geometry, elements

def write_xyz_file(geometry, elements, file_name):

    """
    writes geometry of shape [[Element, x, y, z]...] to an xyz_files

    geometry: list of cartesian coordinates of [[x,y,z]...] (Type: list, shape = (number_of_atoms, 3))
    elements: list of atoms in the molecule (Type: list, shape = (number_of_atoms,)).]

    """ 

    print("New file name: ", file_name)

    n_atoms = len(elements)

    geometry_string = [[str(coordinate) for coordinate in coordinates] for coordinates in geometry]

    geometry_lines = [element + " \t  " + " \t ".join(coordinates) for coordinates, element in zip(geometry_string, elements)]

    new_file = str(n_atoms) + " \n " + " \n" +  " \n".join(geometry_lines)

    with open(file_name, "w") as file:

        file.write(new_file) 

if __name__ == "__main__":

    import sys

    file_to_read = sys.argv[1]

    print("Old file:", file_to_read)

    n_atoms, lines = read_xyz(file_to_read)

    geometry, elements = convert_xyz(lines)

    enantiomer = [[-x for x in line ]for line in geometry]

    if file_to_read.startswith("r_"):
            
        new_file = file_to_read.replace("r_", "s_")

    elif file_to_read.startswith("s_"):
            
        new_file = file_to_read.replace("s_", "r_")

    elif file_to_read.startswith("ss_"):
            
        new_file = file_to_read.replace("ss_", "rr_")

    elif file_to_read.startswith("rr_"):
            
        new_file = file_to_read.replace("rr_", "ss_")

    elif file_to_read.startswith("sr_"):
            
        new_file = file_to_read.replace("sr_", "rs_")

    elif file_to_read.startswith("rs_"):
            
        new_file = file_to_read.replace("rs_", "sr_")

    else:
	    new_file = "2_"+file_to_read 

    write_xyz_file(enantiomer, elements, new_file)

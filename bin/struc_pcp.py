#!/usr/bin/env python3
import pandas as pd
import pubchempy as pcp
import sys 


name = sys.argv[1]

if name.endswith(".csv"):

    df = pd.read_csv(name)

    molecules = df["molecules"].values

    print(molecules)

else:

    molecules = [name]


for molecule in molecules:

    c = pcp.get_compounds(molecule, 'name', record_type='3d')


    for i in range(len(c)):

        xyz = c[i].to_dict(properties=['atoms'])
        
        file_name = molecule.replace(" ", "_")

        if i == 0:

            with open("s_"+file_name.lower()+".xyz", "w") as file:
                print(str(len(xyz["atoms"])) + "\n", file= file)
                for atom in xyz["atoms"]:
                    print(atom["element"] +"      " + str(atom["x"]) +"      " + str(atom["y"])+"      " + str(atom["z"]), file=file)

        else:

            with open(f"{i+1}_{file_name.lower()}.xyz", "w") as file:
                print(str(len(xyz["atoms"])) + "\n" + " \n", file= file)
                for atom in xyz["atoms"]:
                    print(atom["element"] +"      " + str(atom["x"]) +"      " + str(atom["y"])+"      " + str(atom["z"]) , file=file)

    

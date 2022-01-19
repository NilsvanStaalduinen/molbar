#!/bin/bash

obabel *.xyz -osdf -m 

#touch smiles.txt

#for n in *.sdf ; do

    smiles=$(lewis_structures.py $n)

    echo $smiles >> smiles.txt

    wait

    rm $n

done
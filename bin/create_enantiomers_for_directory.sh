#!/bin/bash

for n in *.xyz ; do

    filename=$(echo $n | sed "s/\.xyz//g")

    create_enantiomer.py $n > $filename_enantiomer.xyz

done
    

    

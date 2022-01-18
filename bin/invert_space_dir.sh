#!/bin/bash

for n in *.xyz ; do

    filename=$(echo $n | sed "s/\.xyz//g")

    invert_space.py $n > 2_$filename.xyz

done
    

    

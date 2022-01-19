#!/bin/bash

obabel *.xyz -osdf -m 

for n in *.sdf ; do

    echo $n

    lewis_structures.py $n

    wait

    rm $n

done
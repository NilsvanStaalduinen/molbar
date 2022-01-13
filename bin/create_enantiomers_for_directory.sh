#!/bin/bash

for n in *.xyz ; do

    dirname=$(echo $n | sed "s/\.xyz//g")

    mkdir $dirname

    mv $n $dirname/coord.xyz

    cd $dirname

    create_enantiomer.py coord.xyz

    cd ..
done
    

    
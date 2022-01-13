#!/bin/bash

for d in * ; do

    cd $d
    mv coord.xyz ../$d.xyz
    cd ..
done
    

    

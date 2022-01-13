#!/bin/bash

for n in *.xyz ; do

    file=$(echo $n | sed "s/\.xyz//g")

    barcode.py $n

done
    

    

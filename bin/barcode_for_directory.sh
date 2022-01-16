#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate

touch barcode.csv

echo "molecule, barcode" >> barcode.csv

for n in *.xyz ; do

    echo $n

    file=$(echo $n | sed "s/\.xyz//g")

    barcode=$(barcode.py $n)

    echo "$file, $barcode" >> barcode.csv

done


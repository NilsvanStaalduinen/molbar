#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate

mkdir success

touch barcode.csv

echo "Molecule,Molecular Barcode" >> barcode.csv

barcode () {
  file=$(echo $n | sed "s/\.xyz//g")
  barcode=$(barcode.py $n)
  echo "$file, $barcode" >> barcode.csv
  mv $n success
}

N=8
for n in *.xyz ; do
    ((i=i%N)); ((i++==0)) && wait
    echo $n
    barcode &
done


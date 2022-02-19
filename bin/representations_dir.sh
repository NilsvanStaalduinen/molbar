#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate

touch barcode.csv

echo -e "Molecule\tMolBar\tSMILES\tInChI" >> barcode.csv

barcode () {
  file=$(echo $n | sed "s/\.xyz//g")
  barcode=$(barcode.py $n)
  smiles=$(obabel -ixyz $n --title -ocan)
  inchi=$(obabel -ixyz $n -w -oinchi)
  echo -e "$file\t$barcode\t$smiles\t$inchi" >> barcode.csv
}

N=8
for n in *.xyz ; do
    ((i=i%N)); ((i++==0)) && wait
    barcode &

done


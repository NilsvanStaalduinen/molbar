#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate

touch molbar.log
touch smiles.log
touch inchi.log

barcode () {
  file=$(echo $n | sed "s/\.xyz//g")
  barcode=$(barcode.py $n 2>>molbar.log)
  echo -e $barcode > $file.mb 
}

smiles () {
  file=$(echo $n | sed "s/\.xyz//g")
  smiles=$(obabel -ixyz $n --title -ocan 2>>smiles.log) 
  echo -e $smiles > $file.sm 
}


inchi () {
  file=$(echo $n | sed "s/\.xyz//g")
  inchi=$(obabel -ixyz $n -w -oinchi 2>>inchi.log)
  echo -e $inchi > $file.inc
}

total=$(ls | wc -l)

N=16
j=0
for n in *.xyz ; do
    ((i=i%N)); ((i++==0)) && wait
    barcode &
    smiles &
    inchi &
    j=$((j+1))
    echo -ne "Progress: $[ ($j+1)*100/$total]%\r";
done


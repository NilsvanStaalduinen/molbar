#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate
touch molbar.log
barcode () {
  file=$(echo $n | sed "s/\.xyz//g")
  barcode=$(barcode.py $n)
  echo -e $barcode > $file.mb 2>>molbar.log
}

total=$(ls | wc -l)

N=16
j=0
for n in *.xyz  ; do
    ((i=i%N)); ((i++==0)) && wait
    barcode & 
    j=$((j+1))
    echo -ne "Progress: $[ ($j+1)*100/$total]%\r";
done

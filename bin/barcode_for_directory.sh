#!/bin/bash
touch barcode.csv

echo "molecule, barcode" >> barcode.csv

for n in *.xyz ; do

    echo $n

    file=$(echo $n | sed "s/\.xyz//g")

    barcode=$(molbar $n)

    echo "$file, $barcode" >> barcode.csv

done


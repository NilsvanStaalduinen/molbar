#!/bin/bash

MOLBAR_DIR=$(builtin cd $dir; pwd)

source $MOLBAR_DIR/molbar/venv/bin/activate

touch barcode.csv

echo "Molecule,MolBar" >> barcode.csv

barcode () {
  file=$(echo $n | sed "s/\.xyz//g")
  barcode=$(barcode.py $n)
  echo "$file, $barcode" >> barcode.csv
}

N=16
for n in 0_10300.xyz 1_10300.xyz 2_10300.xyz 3_10300.xyz 4_10300.xyz 5_10300.xyz 0_15075.xyz 1_15075.xyz 2_15075.xyz 3_15075.xyz 4_15075.xyz 5_15075.xyz 0_15075.xyz 1_15075.xyz 2_15075.xyz 3_15075.xyz 4_15075.xyz 5_15075.xyz 0_15075.xyz 1_15075.xyz 2_15075.xyz 3_15075.xyz 4_15075.xyz 5_15075.xyz 0_18304.xyz 1_18304.xyz 2_18304.xyz 3_18304.xyz 4_18304.xyz 5_18304.xyz 0_18304.xyz 1_18304.xyz 2_18304.xyz 3_18304.xyz 4_18304.xyz 5_18304.xyz 0_18304.xyz 1_18304.xyz 2_18304.xyz 3_18304.xyz 4_18304.xyz 5_18304.xyz 0_19753.xyz 1_19753.xyz 2_19753.xyz 3_19753.xyz 4_19753.xyz 5_19753.xyz 0_19753.xyz 1_19753.xyz 2_19753.xyz 3_19753.xyz 4_19753.xyz 5_19753.xyz 0_19753.xyz 1_19753.xyz 2_19753.xyz 3_19753.xyz 4_19753.xyz 5_19753.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_19838.xyz 1_19838.xyz 2_19838.xyz 3_19838.xyz 4_19838.xyz 5_19838.xyz 0_22726.xyz 1_22726.xyz 2_22726.xyz 3_22726.xyz 4_22726.xyz 5_22726.xyz 0_24216.xyz 1_24216.xyz 2_24216.xyz 3_24216.xyz 4_24216.xyz 5_24216.xyz 0_24216.xyz 1_24216.xyz 2_24216.xyz 3_24216.xyz 4_24216.xyz 5_24216.xyz 0_24216.xyz 1_24216.xyz 2_24216.xyz 3_24216.xyz 4_24216.xyz 5_24216.xyz 0_24216.xyz 1_24216.xyz 2_24216.xyz 3_24216.xyz 4_24216.xyz 5_24216.xyz 0_26761.xyz 1_26761.xyz 2_26761.xyz 3_26761.xyz 4_26761.xyz 5_26761.xyz 0_26761.xyz 1_26761.xyz 2_26761.xyz 3_26761.xyz 4_26761.xyz 5_26761.xyz 0_26761.xyz 1_26761.xyz 2_26761.xyz 3_26761.xyz 4_26761.xyz 5_26761.xyz 0_26761.xyz 1_26761.xyz 2_26761.xyz 3_26761.xyz 4_26761.xyz 5_26761.xyz 0_33653.xyz 1_33653.xyz 2_33653.xyz 3_33653.xyz 4_33653.xyz 5_33653.xyz 0_34251.xyz 1_34251.xyz 2_34251.xyz 3_34251.xyz 4_34251.xyz 5_34251.xyz 0_34251.xyz 1_34251.xyz 2_34251.xyz 3_34251.xyz 4_34251.xyz 5_34251.xyz  ; do
    ((i=i%N)); ((i++==0)) && wait
    echo $n
    barcode &
done


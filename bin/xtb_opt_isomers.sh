#!/bin/bash 

export OMP_NUM_THREADS=16

curdir=$(pwd)
 
for n in *.xyz;do

  dirname=$(echo $n | sed "s/\.xyz//g")

  mkdir -p $dirname
  
  mv $n $dirname/coord.xyz

  cd $curdir/$dirname

  xtb coord.xyz --gfn 2 --opt > xtb.out &
  wait

  cp xtbopt.xyz ../$n

  cd $curdir

  rm -r $dirname

done

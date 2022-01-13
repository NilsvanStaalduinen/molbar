#!/bin/bash 

export OMP_NUM_THREADS=16

curdir=$(pwd)
 
for n in *.xyz;do

  dirname=$(echo $n | sed "s/\.xyz//g")

  mkdir -p $dirname
  
  mv $n $dirname/coord.xyz

  cd $curdir/$dirname

  crest coord.xyz --gfn 2 > crest.out &
  
  wait 

  cd $curdir
done

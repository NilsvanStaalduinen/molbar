for f in *.xyz; do
 name=${f%.xyz}
 ENERGY=$(sed -n '2,2p' $f)
 echo $ENERGY > $name.energy
done

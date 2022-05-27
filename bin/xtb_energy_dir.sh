
for f in *.xyz; do
 name=${f%.xyz}
 ENERGY=$(tac $f | grep -m 1 'energy' | awk '{print $2}')
 echo $ENERGY > $name.energy
done


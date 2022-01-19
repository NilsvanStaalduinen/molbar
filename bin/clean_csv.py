#!/usr/bin/env python3

import pandas as pd
import sys
import string

df = pd.read_csv(sys.argv[1])

df["Molecule"]= df["Molecule"].apply(lambda x: x.replace("rr_", "($R,R$)-").replace("ss_", "($S,S$)-").replace("rs_", "($R,S$)-").replace("sr_", "($S,R$)-").replace("r_", "($R$)-").replace("s_", "($S$)-").replace("_"," ").title())

df.sort_values(by="Molecule")
df.to_csv(sys.argv[1], index=False)

# -*- coding: utf-8 -*-

import sys
import time
import json
from tqdm import tqdm
from joblib import Parallel,delayed
from molbar.calculate_molbar import calc_molbar
from molbar.helper.parser import MolParser
#!/Users/nilsvanstaalduinen/molbar/venv/bin/python3

def get_molbar(file="coord.xyz", debug=False, omb = False, timing = False, gfn = 0):

    if timing | debug:

        start = time.time()

    barcode, debug_info = calc_molbar(file, verbose=debug, gfn_version=gfn)

    if timing | debug:

        end = time.time()

        duration = round(end-start, 4)

    if (timing) & (debug == False):

        print("Timing [s]: " + str(duration), file=sys.stderr)


    if omb:

        output = file.replace(".xyz", ".mb")

        with open(output, 'w') as output_file:

            print(barcode, file=output_file)

    else:
        print(barcode, file=sys.stdout)

    if debug:

        debug_json = file.replace(".xyz", ".debug.json")

        debug_info["timing"] = duration

        with open(debug_json, 'w') as debug_file:

            json.dump({}, debug_file, indent=8)

        

def molbar(files=None, debug=False, threads=1, omb=False, timing=False, gfn=0):

    if omb == True:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing, gfn=gfn)
                                        for file in tqdm(files, file=sys.stdout))
    else:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing, gfn=gfn)
                                            for file in files)



def main():

    arguments = MolParser().return_arguments()

    molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],  omb=arguments["omb"],  timing=arguments["time"],  gfn=arguments["gfn"])


if __name__ == '__main__':

    main()

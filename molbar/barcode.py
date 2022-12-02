
#!/Users/nilsvanstaalduinen/molbar/venv/bin/python3
# -*- coding: utf-8 -*-

import sys
import time
import json
from tqdm import tqdm
from joblib import Parallel,delayed
from molbar.molecule import Molecule
from molbar.helper.parser import MolParser


def get_molbar(file="coord.xyz", debug=False, omb = False, timing = False, gfn = 0):
    """
    Calls the calc_molbar function of the calculate_molbar module with the given parameters.
    Further prints out timings to stdout (--time) or debug file (--debug) if specified.

    Args:
        file (list): file path. Defaults to "coord.xyz".
        debug (bool, optional): if debug file should be generated. Defaults to False.
        omb (bool, optional): if MolBar should be stored in .mb-file. Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
        gfn (int, optional): GFNn-xTB version for WBO calculation.. Defaults to 0.
    """    

    if timing | debug:

        start = time.time()

    molecule = Molecule(file, verbose=debug, gfn_version=gfn)

    
    """
    barcode = molecule.get_molbar()

    debug_info = molecule.get_debug()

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

            json.dump(debug_info, debug_file, indent=8)

    """

def molbar(files: list, debug=False, threads=1, omb=False, timing=False, gfn=0):
    """
    Calls get_molbar function using the joblib.Parallel class. If MolBar is stored to .mb-file and not printed to stdout,
    tqdm is used to generate a progress bar. 

    Args:
        files (list): list of file path. 
        debug (bool, optional): if debug file should be generated. Defaults to False.
        threads (int, optional): number of threads (if several .xyz should be handled in parallel). Defaults to 1.
        omb (bool, optional): if MolBar should be stored in .mb-file. Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
        gfn (int, optional): GFNn-xTB version for WBO calculation.. Defaults to 0.
    """    


    if omb == True:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing, gfn=gfn)
                                        for file in tqdm(files, file=sys.stdout))
    else:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing, gfn=gfn)
                                            for file in files)


def main() -> None:
    """
    Main function, called if MolBar is executed in commandline. Collects arguments parsed in commandline and calls the molbar function with those arguments.
    MolBar is either printed to stdout or written to .mb-file if --omb is called.  
    """    

    arguments = MolParser().return_arguments()

    molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],  omb=arguments["omb"],  timing=arguments["time"],  gfn=arguments["gfn"])


if __name__ == '__main__':

    main()

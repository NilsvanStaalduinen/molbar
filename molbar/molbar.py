import sys
import time
import json
from tqdm import tqdm
from joblib import Parallel,delayed
from molbar.molecule import Molecule
from molbar.helper.parser import MolParser


def get_molbar(file="coord.xyz", debug=False, omb = False, timing = False):
    """
    Calls the calc_molbar function of the calculate_molbar module with the given parameters.
    Further prints out timings to stdout (--time) or debug file (--debug) if specified.

    Args:
        file (list): file path. Defaults to "coord.xyz".
        debug (bool, optional): if debug file should be generated. Defaults to False.
        omb (bool, optional): if MolBar should be stored in .mb-file. Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
    """    

    if timing | debug:

        start = time.time()

    molecule = Molecule(file)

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


def calculate(files: list, debug=False, threads=1, omb=False, timing=False, progress=False):
    """
    Calls get_molbar function using the joblib.Parallel class. If MolBar is stored to .mb-file and not printed to stdout,
    tqdm is used to generate a progress bar. 

    Args:
        files (list): list of paths for files. 
        debug (bool, optional): if debug file should be generated. Defaults to False.
        threads (int, optional): number of threads (if several .xyz should be handled in parallel). Defaults to 1.
        omb (bool, optional): if MolBar should be stored in .mb-file. Defaults to False.
        timing (bool, optional): if timings should be printed out. Defaults to False.
        progress (bool, optional): use a progress bar to illustrate the progress.
    """    


    if progress == True:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing)
                                        for file in tqdm(files, file=sys.stdout))
    else:

        Parallel(n_jobs=threads)(delayed(get_molbar)(file=file, debug=debug, omb=omb, timing=timing)
                                            for file in files)


def main() -> None:
    """
    Main function, called if MolBar is executed in commandline. Collects arguments parsed in commandline and calls the molbar function with those arguments.
    MolBar is either printed to stdout or written to .mb-file if --omb is called.  
    """    

    arguments = MolParser().return_arguments()

    calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],  omb=arguments["omb"],  timing=arguments["time"],  progress=arguments["progress"])


if __name__ == '__main__':

    main()

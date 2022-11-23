#!/Users/nilsvanstaalduinen/molbar/venv/bin/python3
# -*- coding: utf-8 -*-

import sys
from joblib import Parallel, delayed
import sys
import time
import json
import argparse
from tqdm import tqdm
from molbar2.calculate_molbar import calc_molbar


def get_molbar(file_path: str, arguments: argparse.Namespace) -> None:
    """
    Collects and processes arguments for MolBar generation. Calls MolBar. 

    Args:
        file_path (str): path to file containing cartesian coordinates for the molecule (.xyz file-type)
        arguments (argparse.Namespace): parsed command-line arguments 
    """    

    if arguments.time | arguments.debug:

        start = time.time()

    if arguments.gfn:

        molbar, debug = calc_molbar(file_path, gfn_version=arguments.gfn,
                          verbose=arguments.debug, parallel=arguments.parallel)

    else:

        molbar, debug = calc_molbar(file_path, verbose=arguments.debug, parallel=arguments.parallel)

    if arguments.time | arguments.debug:

        end = time.time()

        duration = round(end-start, 4)

    if arguments.debug:

        debug_json = file_path.replace(".xyz", ".debug.json")

        debug["timing"] = duration

        with open(debug_json, 'w') as debug_file:

            json.dump(debug, debug_file, indent=8)

    if (arguments.time) & (arguments.debug == False):

        print("Timing [s]: " + str(duration), file=sys.stderr)

    if arguments.omb:

        output = file_path.replace(".xyz", ".mb")

        with open(output, 'w') as output_file:

            print(molbar, file=output_file)

    else:
        print(molbar, file=sys.stdout)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("files", type=str,  nargs='+', help=".xyz-file(s)")

    parser.add_argument("-d", "--debug", action="store_true",
                        help="Increase output verbosity for debugging")

    parser.add_argument("-T", "--threads", type=int,
                        help="set number of threads")

    parser.add_argument("-omb", "--omb", action="store_true",
                        help="saving MolBar to .mb file")

    parser.add_argument("-t", "--time", action="store_true",
                        help="print out timings.")

    parser.add_argument("-g", "--gfn", type=int,
                        help="Used gfn version for bond order calculation")

    args = parser.parse_args()

    if args.threads:

        threads = args.threads

    else:

        threads = 4

    if len(args.files) > 2:

        args.parallel = True

        if args.omb:

            Parallel(n_jobs=threads)(delayed(get_molbar)(file, args)
                                     for file in tqdm(args.files, file=sys.stdout))

        else:

            Parallel(n_jobs=threads)(delayed(get_molbar)(file, args)
                                     for file in args.files)

    elif len(args.files) == 1:

        args.parallel = False

        get_molbar(args.files[0], args)


if __name__ == '__main__':

    main()

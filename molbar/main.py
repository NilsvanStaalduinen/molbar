import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.barcode import MolBar
from molbar.misc.merge_mb import MergeMB


def init_molbar(file="coord.xyz", debug=False, omb=False, timing=False):

    MolBar(file, debug, omb, timing)

def molbar(files: list, debug=False, threads=1, omb=False, timing=False, progress=False, merge=False):

    if merge:

        MergeMB(files)
    
    elif progress:

        Parallel(n_jobs=threads)(delayed(init_molbar)(file=file, debug=debug, omb=omb, timing=timing) for file in tqdm(files, file=sys.stdout))

    else:

        Parallel(n_jobs=threads)(delayed(init_molbar)(file=file, debug=debug, omb=omb, timing=timing) for file in files)
    


def main() -> None:
    """
    Main function, called if MolBar is executed in commandline. Collects arguments parsed in commandline and calls the molbar function with those arguments.
    MolBar is either printed to stdout or written to .mb-file if --omb is called.  
    """

    arguments = MolParser().return_arguments()

    molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
           omb=arguments["omb"],  timing=arguments["time"],  merge=arguments["merge"],  progress=arguments["progress"])


if __name__ == '__main__':

    main()

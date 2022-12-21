import sys
import time
import pkg_resources
from tqdm import tqdm
from joblib import Parallel,delayed
#from molbar.barcode import Barcode
#from molbar.helper.parser import MolParser


class MolBar:

    def __init__(self, file="coord.xyz", debug=False, omb = False, timing = False) -> None:

        self.file = file

        self.debug = debug

        self.omb = omb

        self.timing = timing 

        self.calc_molbar


    def calc_molbar(self):

        if self.timing | self.debug:

            start = time.time()

        barcode = Barcode(self.file)

        self.topography_spectrum = barcode.topography

        self.tautomer_spectrum = barcode.topography

        self.enantiomeric_spectrum = barcode.enantiomeric

        self.diastereomeric_spectrum = barcode.diastereomeric

        if self.timing | self.debug:

            end = time.time()

            duration = round(end-start, 4)

        if (self.timing) & (self.debug == False):

            print("Timing [s]: " + str(duration), file=sys.stderr)

        if self.omb:

            output = self.file.replace(".xyz", ".mb")

            with open(output, 'w') as output_file:

                print(barcode, file=output_file)

        else:
            print(barcode, file=sys.stdout)

    def return_barcode(self):

        topology_barcode = " ".join([str(eps) for eps in self.topology_spectrum])

        tautomer_barcode = " ".join([str(eps) for eps in self.topology_spectrum])

        enantiomeric_barcode = " ".join([str(eps) for eps in self.enantiomeric_spectrum])

        diastereomeric_barcode = " ".join([str(eps) for eps in self.enantiomeric_spectrum])

        version = pkg_resources.require("molbar")[0].version

        molbar = f"MolBar | {version} | {self.topology_barcode} | {self.topology_barcode_non_hydrogen} | {self.enantiomeric_barcode} | {self.diastereomeric_barcode} "

        return molbar
 



def get_molbar(files: list, debug=False, threads=1, omb=False, timing=False, progress=False):
    """
    Calls get_molbar function using the joblib.Parallel class. If MolBar is stored to .mb-file and not printed to stdout,
    tqdm is used to generate a progress bar. 

    Args:
        files (list): list of file paths. 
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

    get_molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],  omb=arguments["omb"],  timing=arguments["time"],  progress=arguments["progress"])


if __name__ == '__main__':

    main()

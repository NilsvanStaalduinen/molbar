import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.modes.identifier import Identifier
from molbar.modes.opt import FullOpt
from molbar.modes.clean_db import CleanDB
import copy
import signal

def _init_calc(file="coord.xyz", single_constraint={}, debug=False, save=False, timing=False, mode="mb", commandline=False):
    """
    Initializes the calculation of the molecular barcode for a single file with a single constraint.

    Args:
        file (str): The path to the input file to be processed.
        single_constraint (dict): A dictionary containing the constraint for the calculation.
        debug (bool): Whether to print debugging information.
        save (bool): Whether to save the result to a file.
        timing (bool): Whether to print the duration of the calculation.
        mode (str): The mode to use for the calculation.
        commandline (bool): Whether to print the result to the command line.

    Returns:
        If `commandline` is True, returns None. Otherwise, returns a list with two items:
        the path to the input file, and the molecular barcode as a string.
    """

    
    if mode != "opt":
        # If we're not in optimization mode, calculate the molecular barcode using the Identifier class.
        Id = Identifier(file, single_constraint, debug, save, timing, mode=mode)
        
        mb = Id.calc_identifier()

        if mode  == "confacc":
            # If we're in confacc mode, no identifier is calculated.
            return

        if timing:
            # Print the duration of the calculation if `timing` is True.
            print("Duration [s]: " + str(Id.duration), file=sys.stderr)

        if save:
            # If `save` is True, save the result to a file.
            output = file.replace(".xyz", ".mb")
            with open(output, 'w') as output_file:
                print(mb, file=output_file)

        elif (commandline) & (not save):
            # If we're in command line mode and `save` is False, print the result to the command line.
            print(mb, file=sys.stdout)

        elif (not commandline):
            # If we're not in command line mode, return the result as a list.
            return [file, mb]
        
        else:
            return
    
    else:
        # If we're in optimization mode, run FullOpt and return None.
        Opt = FullOpt(file, single_constraint)

        Opt.run_opt()
        


def calculate(files: list, debug=False, threads=1, save=False, timing=False, all_constraints = [], progress=False, remove=False, mode="mb", _commandline=False):
    """
    Calculates the molecular barcode for multiple files with multiple constraints in parallel.

    Args:
        files (list): A list of input file paths to be processed.
        debug (bool): Whether to print debugging information.
        threads (int): The number of threads to use for parallel processing.
        save (bool): Whether to save the result to a file.
        timing (bool): Whether to print the duration of the calculation.
        all_constraints (list): A list of dictionaries containing the constraints for the calculations.
        progress (bool): Whether to display a progress bar during processing.
        remove (bool): Whether to remove all previously calculated molecular barcodes from the database.
        mode (str): The mode to use for the calculations.

    Returns:
        If `commandline` is True, returns None. Otherwise, returns a 2-by-n array where
        the first row contains the input file paths and the second row contains the
        molecular barcodes as strings.
    """

    if remove:

        CleanDB(files)

    elif all_constraints:
        
        if progress:

            Parallel(n_jobs=threads)(delayed(_init_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in tqdm(zip(all_constraints, files), file=sys.stdout))

        else:

            Parallel(n_jobs=threads)(delayed(_init_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in zip(all_constraints, files))
    
    else:

        if progress:

            Parallel(n_jobs=threads)(delayed(_init_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in tqdm(files, file=sys.stdout))

        else:

            Parallel(n_jobs=threads)(delayed(_init_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in files)
    

    if _commandline == False:

        return []


def main() -> None:

    arguments = MolParser().return_arguments()

    calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
           save=arguments["save"],  timing=arguments["time"],  all_constraints=arguments["constraints"],  remove=arguments["remove"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)

if __name__ == '__main__':

    main()

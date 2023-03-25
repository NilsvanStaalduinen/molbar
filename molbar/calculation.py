import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.modes.identifier import Identifier
from molbar.modes.opt import FullOpt
from molbar.modes.clean_db import CleanDB
from typing import List

def init_calc(file: str = "coord.xyz", constraints: dict = {}, debug: bool = False, save: bool = False, timing: bool = False, mode: str = "mb") -> None:
    """
    Initializes a calculation with the specified parameters.

    Parameters:
    file (str): the name of the file to be used for the calculation
    constraints (dict): a dictionary of constraints to be used in the calculation
    debug (bool): whether or not to enable debugging mode
    save (bool): whether or not to save the results of the calculation
    timing (bool): whether or not to time the calculation
    mode (str): the mode to be used in the calculation

    Returns:
    None
    """
    if mode != "opt":

        Identifier(file, constraints, debug, save, timing, mode=mode)
        
    else:
        FullOpt(file, constraints)


def calculate(files: List[str], debug: bool = False, threads: int = 1, save: bool = False, timing: bool = False, constraints: List[dict] = [], progress: bool = False, remove: bool = False, mode: str = "mb") -> None:
    """
    Calculates the specified files with the given parameters.

    Parameters:
    files (List[str]): a list of file names to be used in the calculations
    debug (bool): whether or not to enable debugging mode
    threads (int): the number of threads to use in the calculation
    save (bool): whether or not to save the results of the calculations
    timing (bool): whether or not to time the calculations
    constraints (List[dict]): a list of dictionaries of constraints to be used in the calculations
    progress (bool): whether or not to show a progress bar
    remove (bool): whether or not to remove the files from the database
    mode (str): the mode to be used in the calculations

    Returns:
    None
    """
    if remove:
        CleanDB(files)
    else:
        files_and_constraints = zip(files, constraints)
        job_args = [(file, constraint, debug, save, timing, mode) for file, constraint in files_and_constraints]
        jobs = (delayed(init_calc)(*args) for args in job_args)
        if progress:
            jobs = tqdm(jobs, total=len(files), file=sys.stdout)
        Parallel(n_jobs=threads)(jobs)
    
def main() -> None:    
    """
    Parses command-line arguments and runs the calculation.
    """
    arguments = MolParser().return_arguments()
    calculate(files=arguments["files"], debug=arguments["debug"], threads=arguments["threads"], save=arguments["save"], timing=arguments["time"], constraints=arguments["constraints"], remove=arguments["remove"], progress=arguments["progress"], mode=arguments["mode"])
    
if __name__ == '__main__':
    main()


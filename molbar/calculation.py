import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.modes.identifier import Identifier
from molbar.modes.opt import FullOpt
from molbar.modes.clean_db import CleanDB
import copy

def init_calc(file="coord.xyz", single_constraint={}, debug=False, save=False, timing=False, mode="mb"):

    if mode != "opt":

        Identifier(file, single_constraint, debug, save, timing, mode=mode)

    else:

        FullOpt(file, single_constraint)

        
def calculate(files: list, debug=False, threads=1, save=False, timing=False, all_constraints = [], progress=False, remove=False, mode="mb"):
    
    if remove:

        CleanDB(files)
        
    elif progress:

        Parallel(n_jobs=threads)(delayed(init_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode) for single_constraint, file in tqdm(zip(all_constraints, files), file=sys.stdout))

    else:

        Parallel(n_jobs=threads)(delayed(init_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode) for single_constraint, file in zip(all_constraints, files))
    


def main() -> None:

    arguments = MolParser().return_arguments()

    calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
           save=arguments["save"],  timing=arguments["time"],  all_constraints=arguments["constraints"],  remove=arguments["remove"], progress=arguments["progress"], mode=arguments["mode"])


if __name__ == '__main__':

    main()

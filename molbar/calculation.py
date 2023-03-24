import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.modes.identifier import Identifier
from molbar.modes.opt import FullOpt
from molbar.modes.clean_db import CleanDB


def init_calc(file="coord.xyz", constraints={}, debug=False, save=False, timing=False, mode="mb"):

    if mode != "opt":

        Identifier(file, constraints, debug, save, timing, mode=mode)

    else:

        FullOpt(file, constraints)

        
def calculate(files: list, debug=False, threads=1, save=False, timing=False, constraints = [], progress=False, remove=False, mode="mb"):

    if remove:

        CleanDB(files)
        
    
    elif progress:

        Parallel(n_jobs=threads)(delayed(init_calc)(file=file, constraints=constraints, debug=debug, save=save, timing=timing, mode=mode) for file in tqdm(files, file=sys.stdout))

    else:

        Parallel(n_jobs=threads)(delayed(init_calc)(file=file, constraints=constraints, debug=debug, save=save, timing=timing, mode=mode) for file in files)
    


def main() -> None:

    arguments = MolParser().return_arguments()

    calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
           save=arguments["save"],  timing=arguments["time"],  constraints=arguments["constraints"],  remove=arguments["remove"], progress=arguments["progress"], mode=arguments["mode"])


if __name__ == '__main__':

    main()

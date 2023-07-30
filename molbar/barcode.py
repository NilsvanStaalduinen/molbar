import os
import sys
import copy
import time 
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.molgraph.molgraph import MolGraph
from molbar.topography.unification import unify_fragments
from molbar.barcodes.barcodes import get_barcode
from molbar.helper.debug import write_debug
from molbar.exceptions.error import MolBarGenerationError

def get_molbar(files: list, debug=False, threads=1, save=False, timing=False, constraints = [], progress=False,  mode="mb", _commandline=False):

    if isinstance(files, str):

        if isinstance(constraints, list):

            if len(constraints) > 0:

                constraints = constraints[0]

            else:

                constraints = {}

        return _run_calc(file=files, single_constraint=constraints, debug=debug, save=save, timing=timing, mode="mb", commandline=_commandline)
      
    if constraints:
        
        if progress:

            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in tqdm(zip(constraints, files), total=len(files), file=sys.stdout))

        else:

            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in zip(constraints, files))
    
    else:

        if progress:

            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in tqdm(files, total=len(files), file=sys.stdout))

        else:

            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in files)
    
    if (_commandline == False) & (save == False):
        
        return results
    

def _run_calc(file="coord.xyz", single_constraint={}, debug=False, save=False, timing=False, mode="mb", commandline=False):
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

        start = time.time()

        try:

            mb = _get_molbar(file, single_constraint, debug)

        except:
            
            raise MolBarGenerationError(file)

        end = time.time()
        
        if timing:
            # Print the duration of the calculation if `timing` is True.
            print("Duration [s]: " + str(np.round(end-start, 3)), file=sys.stderr)

        if save:
            # If `save` is True, save the result to a file.
            output = file.replace(".xyz", ".mb").replace(".coord", ".mb").replace(".sdf", ".mb").replace(".mol", ".mb")
            with open(output, 'w') as output_file:
                print(mb, file=output_file)

        elif (commandline) & (not save):
            # If we're in command line mode and `save` is False, print the result to the command line.
            print(mb, file=sys.stdout)

        elif (not commandline):
            # If we're not in command line mode, return the result as a list.
            _, fname = os.path.split(file)
            return [fname, mb]
        
        else:
            pass
    
    else:
        # If we're in optimization mode, run FullOpt and return None.
        pass
      
def _get_molbar(file, single_constraint, debug):
    
    molgraph = MolGraph()

    molgraph.from_file(filepath=file)

    molgraph.define_edges()

    molgraph.set_nodes_visible(include_all=True)

    molgraph.assign_bond_orders()

    molgraph.set_nodes_visible(include_all=True)
    
    molgraph.calculate_priorities()

    molgraph.detect_cycles()

    molgraph.set_nodes_visible(include_all=True)

    molgraph.classify_nodes_geometry(is_adjacent_visible=True)

    molgraph.constrain_nodes_angles(is_adjacent_visible=True)

    molgraph.set_nodes_visible(include_all=True)
 
    molgraph.add_db_dihedral_constraints()

    molgraph.add_cycle_dihedral_constraints()

    molgraph.set_nodes_visible(include_all=True)

    molgraph.rigid_fragmentation(include_all=True)

    molgraph.set_nodes_visible(include_all=True)

    filename_with_extension = os.path.basename(file)

    parent_directory = os.path.dirname(file)

    filename, extension = os.path.splitext(filename_with_extension)

    debug_path = os.path.join(parent_directory, "debug_"+filename+"_"+extension.replace(".", ""))

    molgraph = unify_fragments(molgraph, write_trj=debug, debug_path=debug_path)

    molbar_str = get_barcode(molgraph)

    if debug:

        write_debug(molbar_str, molgraph, debug_path)

    return molbar_str

if __name__ == "__main__":

    _get_molbar("/Users/nilsvanstaalduinen/felix/cluster_0.7.0/cluster_1.xyz", {}, True)
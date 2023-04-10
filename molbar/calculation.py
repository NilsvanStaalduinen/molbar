import sys
from tqdm import tqdm
from joblib import Parallel, delayed
from molbar.helper.parser import MolParser
from molbar.modes.identifier import Identifier
from molbar.modes.opt import FullOpt
from molbar.modes.clean_db import CleanDB
import copy

class MolBar:

    def calculate(self, files: list, debug=False, threads=1, save=False, timing=False, constraints = [], progress=False,  mode="mb", _commandline=False):
        """
        Calculates MolBar for multiple files with multiple constraints in parallel.

        Args:
            files (list(str)): A list of input file paths to be processed (either .xyz or .coord files).

            mode (str): The mode to use for the calculations (either "mb" (default, calculates MolBar), "topo" (topology part only) or "opt" (using stand-aloneforce field idealization, writes ".log" with trajectory and ".opt" with final structure))

            threads (int): The number of threads to use for parallel processing of several files. MolBar generation for a single file is not parallelized. 
            
            save (bool): Whether to save the result to a file of type "filename.mb"

            debug (bool): Whether to print debugging information. Writes a "filename/" directory containing a json file with important information
                         that defines MolBar. Writes idealization trajectories of each fragment to same directory. 

            timing (bool): Whether to print the duration of the calculation (to stdout).

            constraints (list(dict)): A list of dictionaries containing the constraints for the calculations.
                                    Should be used mainly for stand-alone force field optimization and only in exceptional cases for MolBar. 
                                    Atom index counting starts at 1. Angles and dihedrals are given in degrees.
                                    Type:

                                        constraints = [constraint_file1, constraint_file2, ...]

                                        constraint_file1 = [{
                                            "bonds": [[atom_index1, atom_index2]...],
                                            "ideal_bonds": [bond_length,...],
                                            "angles": [[atom_index1, atom_index2, atom_index3]...],
                                            "ideal_angles": [angle,...],
                                            "dihedrals": [[atom_index1, atom_index2, atom_index3, atom_index4]...],
                                            "ideal_dihedrals": [dihedral,...]
                                        }]
            progress (bool): Whether to display a progress bar during processing.

        Usage Example in Python:

            '''
            from molbar.calculation import MolBar
            import os

            path = "path/to/dir"

            files = [os.path.join(path, file) for file in os.listdir(path) if (file.endswith(".xyz"))] 

            MolBar().calculate(files, threads=8, save=True)
            '''
            
        Returns:
            If use as commandline tool, returns None. Otherwise, returns a 2-by-n array where
            the first row contains the input file paths and the second row contains the
            molecular barcodes as strings.
        """
        if constraints:
            
            if progress:

                results = Parallel(n_jobs=threads)(delayed(self._run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in tqdm(zip(constraints, files), total=len(files), file=sys.stdout))

            else:

                results = Parallel(n_jobs=threads)(delayed(self._run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in zip(constraints, files))
        
        else:

            if progress:

                results = Parallel(n_jobs=threads)(delayed(self._run_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in tqdm(files, total=len(files), file=sys.stdout))

            else:

                results = Parallel(n_jobs=threads)(delayed(self._run_calc)(file=file, single_constraint={}, debug=debug, save=save, timing=timing, mode=mode, commandline=_commandline) for file in files)
        
        if (_commandline == False) & (save == False):
            
            return results
        
    def _run_calc(self, file="coord.xyz", single_constraint={}, debug=False, save=False, timing=False, mode="mb", commandline=False):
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
                pass

            if timing:
                # Print the duration of the calculation if `timing` is True.
                print("Duration [s]: " + str(Id.duration), file=sys.stderr)

            if save:
                # If `save` is True, save the result to a file.
                output = file.replace(".xyz", ".mb").replace(".coord", ".mb")
                with open(output, 'w') as output_file:
                    print(mb, file=output_file)

            elif (commandline) & (not save):
                # If we're in command line mode and `save` is False, print the result to the command line.
                print(mb, file=sys.stdout)

            elif (not commandline):
                # If we're not in command line mode, return the result as a list.
                return [file, mb]
            
            else:
                pass
        
        else:
            # If we're in optimization mode, run FullOpt and return None.
            Opt = FullOpt(file, single_constraint)

            Opt.run_opt()
        
    def _clean_up(self, files):
        
        CleanedDB = CleanDB()

        return CleanedDB.clean_up(files)

def main() -> None:

    arguments = MolParser().return_arguments()

    MB = MolBar()

    if arguments["remove"]:

        MB._clean_up(files=arguments["files"])

    else:

        MB.calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
            save=arguments["save"],  timing=arguments["time"],  constraints=arguments["constraints"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)
    
if __name__ == '__main__':

    main()

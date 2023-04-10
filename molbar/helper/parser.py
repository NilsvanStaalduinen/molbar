from argparse import ArgumentParser
from molbar.helper.control import Control

class MolParser(ArgumentParser):
    """
    ArgumentParser-derived objects to collect the arguments given by the commandline. 

    Methods:
        return_arguments -> dict: Returns a dict of all given arguments, containing following keys:

                files: list, paths to .xyz-files.
                debug: bool, if debug file should be generated.
                threads: int, number of threads (if several .xyz should be handled in parallel
                omb: bool, if MolBar should be stored in .mb-file
                time: bool, if timings should be printed out.
                progress: bool, use a progress bar to illustrate the progress.
    """

    def __init__(self) -> None:
        """
        Constructs MolParser object. 

        Args:
            None
        """

        super().__init__()

        self.add_argument("files", type=str,  nargs='+', help="file(s)")

        self.add_argument("-r", "--remove", action="store_true", default=False,
                          help="Detects duplicates and merge unqiue .mb files to one unique.csv. Duplicates are saved to duplicates.csv. Parsed files need to be .mb files. Usage as 'molbar *.mb -r")

        self.add_argument("-i", "--inp", type=str, nargs='+',
                          help="Path to input file to add further constraints. Example input can be found in the documentation.")

        self.add_argument("-d", "--debug", action="store_true", default=False,
                          help="Whether to print debugging information. Writes a \"filename/\" directory containing a json file with important information that defines MolBar. Writes idealization trajectories of each fragment to same directory. ")

        self.add_argument("-T", "--threads", type=int, default=1,
                          help="The number of threads to use for parallel processing of several files. MolBar generation for a single file is not parallelized. Usage as molbar *.xyz -T 8 -s")

        self.add_argument("-s", "--save", action="store_true", default=False,
                          help="Whether to save the result to a file of type \"filename.mb\"")

        self.add_argument("-t", "--time", action="store_true", default=False,
                          help="Print out timings.")

        self.add_argument("-p", "--progress", action="store_true", default=False,
                          help="Use a progress bar to illustrate the progress.")

        self.add_argument("-m", "--mode", type=str, choices=['mb', 'topo', 'confacc', 'opt'], default="mb",
                          help="The mode to use for the calculations (either \"mb\" (default, calculates MolBar), \"topo\" (topology part only) or \"opt\" (using stand-aloneforce field idealization, writes \".log\" with trajectory and \".opt\" with final structure)")

        self.arguments = self.parse_args()

    def return_arguments(self) -> dict:
        """
        return_arguments -> dict: Returns a dict of all given arguments, containing following keys:

                files: list, paths to .xyz-files.
                debug: bool, if debug file should be generated.
                threads: int, number of threads (if several .xyz should be handled in parallel)
                omb: bool, if MolBar should be stored in .mb-file.
                time: bool, if timings should be printed out.
        """

        if self.arguments.inp:

            if len(self.arguments.files) != len(self.arguments.inp):

                raise ValueError(
                    "Number of files and control files do not match.")

            self.arguments.files = sorted(
                self.arguments.files, key=lambda x: x.split(".")[-2])

            self.arguments.inp = sorted(
                self.arguments.inp, key=lambda x: x.split(".")[-2])

            for i in range(len(self.arguments.files)):
                if self.arguments.files[i].split(".")[-2] != self.arguments.inp[i].split(".")[-2]:
                    raise ValueError(
                        "Number of files and control files do not match.")

            constraints = [Control(cfile).read_file()
                           for cfile in self.arguments.inp]
        
        else:

            empty_constraints = {"bonds": [], "ideal_bonds": [], "angles": [], "ideal_angles": [], "dihedrals": [], "ideal_dihedrals": []}

            constraints = [empty_constraints]*len(self.arguments.files)

        return {"files": self.arguments.files, "debug": self.arguments.debug, "threads": self.arguments.threads, "save": self.arguments.save, "time": self.arguments.time, "constraints": constraints, "remove": self.arguments.remove, "progress": self.arguments.progress, "mode": self.arguments.mode}

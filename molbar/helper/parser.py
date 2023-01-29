from argparse import ArgumentParser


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

        self.add_argument("-c", "--clean", action="store_true", default=False,
                          help="remove duplcicates and merge unqiue .mb files to one unique.csv. Duplicates are saved to duplicates.csv")

        self.add_argument("-d", "--debug", action="store_true", default=False,
                          help="Increase output verbosity for debugging")

        self.add_argument("-T", "--threads", type=int, default=1,
                          help="set number of threads")

        self.add_argument("-s", "--save", action="store_true", default=False,
                          help="saving identifier(s) to files (.mb, .smi, .inc)")

        self.add_argument("-t", "--time", action="store_true", default=False,
                          help="print out timings.")

        self.add_argument("-p", "--progress", action="store_true", default=False,
                          help="use a progress bar to illustrate the progress.")

        self.add_argument("-m", "--mode", type=str, default="full",
                          help="select calculation mode: either 'full' (entire MolBar) 'topo' (topology only), 'opt' (idealize whole molecule with force field) 'id' (all identifier MolBar, SMILES and InChI) 'confacc' (graph, ring and priorities only).")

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
        return {"files": self.arguments.files, "debug": self.arguments.debug, "threads": self.arguments.threads, "save": self.arguments.save, "time": self.arguments.time, "clean": self.arguments.clean, "progress": self.arguments.progress, "mode": self.arguments.mode}

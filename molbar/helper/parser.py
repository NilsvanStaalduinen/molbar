from argparse import ArgumentParser

class MolParser(ArgumentParser):
    """_summary_

    Args:
        ArgumentParser (_type_): _description_
    """

    def __init__(self) -> None:
        """_summary_
        """        

        super().__init__()

        self.add_argument("files", type=str,  nargs='+', help=".xyz-file(s)")

        self.add_argument("-d", "--debug", action="store_true", default=False,
                            help="Increase output verbosity for debugging")

        self.add_argument("-T", "--threads", type=int, default=1,
                            help="set number of threads")

        self.add_argument("-omb", "--omb", action="store_true", default=False,
                            help="saving MolBar to .mb file")

        self.add_argument("-t", "--time", action="store_true",default=False,
                            help="print out timings.")

        self.add_argument("-g", "--gfn", nargs='?', const=0, type=int, default=2,
                            help="Used gfn version for bond order calculation")

        self.arguments = self.parse_args()


    def return_arguments(self) -> dict:

        return {"files": self.arguments.files, "debug": self.arguments.debug, "threads": self.arguments.threads, "omb": self.arguments.omb, "time": self.arguments.time, "gfn": self.arguments.gfn}

    


        

        

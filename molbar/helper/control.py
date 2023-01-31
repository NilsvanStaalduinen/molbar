
class Control:
    """
    A class to read a control file. 

    Args:
        _path (str): path to file.
    
    Methods:
        read_file(): Reads in the fixed atoms.

    """    

    def __init__(self, path: str) -> None:
        """
        Constructs all the necassary attributes for the Control object. 

        Args:
            path (str): path to xyz file.
        """        

        self._path = path

    def read_file(self):

        """

        Reads in the fixed atom indices. 

        Returns:

            np.ndarray: fixed atom indices
    
        """        

        with open(self._path, 'r') as file:

            start = False

            constraints = []

            for line in file.readlines():
                
                if line == "$constraint\n":

                    start = True

                elif line == "$end\n":

                    start = False

                if start:

                    splitted_line = line.split(",")

                    if len(splitted_line) == 5:

                        constraint = [self.convert_information(atom, i)for i, atom in enumerate(splitted_line)]

                        constraints.append(constraint)

        return constraints

    def convert_information(self, string, i):

        info = string.replace(" ", "").replace("\n", "")

        if i < 4:

            return int(info)-1

        elif i == 4:

            return float(info)

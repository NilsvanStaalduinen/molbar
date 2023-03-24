from molbar.exceptions.error import NotControlFormat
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

            bonds = []

            angles = []

            dihedrals = []

            for line in file.readlines():
                
                if line == "$constraint\n":

                    start = True

                elif line == "$end\n":

                    start = False

                if start:

                    splitted_line = line.split()

                    try:

                        if splitted_line[0] == "distance:":

                            constraint = [int(splitted_line[1]), int(splitted_line[2]), float(splitted_line[3])]

                            bonds.append(constraint)

                        elif splitted_line[0] == "angle:":

                            constraint = [int(splitted_line[1]), int(splitted_line[2]),int(splitted_line[3]), float(splitted_line[4])]

                            angles.append(constraint)

                        elif splitted_line[0] == "dihedral:":

                            constraint = [int(splitted_line[1]), int(splitted_line[2]),int(splitted_line[3]), int(splitted_line[4]), float(splitted_line[5])]

                            dihedrals.append(constraint)
                    
                    except:

                        raise NotControlFormat(self._path)

        constraints = {"bonds": bonds, "angles": angles, "dihedrals": dihedrals}

        return constraints

    def convert_information(self, string, i):


        info = string.replace(" ", "").replace("\n", "")

        if i < 4:

            return int(info)-1

        elif i == 4:

            return float(info)

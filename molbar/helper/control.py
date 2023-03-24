from molbar.exceptions.error import NotControlFormat


class Control:
    """
    A class to read a control file.

    Args:
        path (str): path to file.

    Methods:
        read_file(): Reads in the fixed atoms.
        get_bond_constraint(): Reads in the bond constraints.
        get_angle_constraint(): Reads in the angle constraints.
        get_dihedral_constraint(): Reads in the dihedral constraints.
    """

    def __init__(self, path: str) -> None:
        """
        Constructs a Control object.

        Args:
            path (str): path to control file.
        """
        self._path = path

    def read_file(self):
        """
        Reads in the constraints from a control file.

        Returns:
            dict: bond, angle, and dihedral constraints with ideal values (if present).
        """
        with open(self._path, 'r') as file:
            start = False
            self.bonds = []
            self.ideal_bonds = []
            self.angles = []
            self.ideal_angles = []
            self.dihedrals = []
            self.ideal_dihedrals = []

            for line in file:
                if "$end" in line:
                    start = False
                if start:
                    try:
                        index = line.index(":")
                        new_line = line[index+1:]
                        self.splitted_line = new_line.replace(" ", "").replace(
                            "\n", "").replace("\t", "").split(",")
                    except:
                        raise NotControlFormat(self._path)

                    try:
                        if "distance" in line:
                            self.get_bond_constraint()
                        elif "angle" in line:
                            self.get_angle_constraint()
                        elif "dihedral" in line:
                            self.get_dihedral_constraint()
                        else:
                            raise NotControlFormat(self._path)
                    except:
                        raise NotControlFormat(self._path)

                if "$constraint" in line:
                    start = True

        constraints = {
            "bonds": self.bonds,
            "ideal_bonds": self.ideal_bonds,
            "angles": self.angles,
            "ideal_angles": self.ideal_angles,
            "dihedrals": self.dihedrals,
            "ideal_dihedrals": self.ideal_dihedrals
        }

        return constraints

    def get_bond_constraint(self):
        """

        Reads in the bond constraints. 

        Returns:

            np.ndarray: bond constraints

        """

        constraint = [int(self.splitted_line[0]), int(self.splitted_line[1])]

        if constraint[0] > constraint[1]:

            constraint = [constraint[1], constraint[0]]

        if len(self.splitted_line) == 3:

            ideal_value = float(self.splitted_line[2])

        else:

            ideal_value = None

        self.bonds.append(constraint)

        self.ideal_bonds.append(ideal_value)

    def get_angle_constraint(self):
        """

        Reads in the angle constraints. 

        Returns:

            np.ndarray: angle constraints

        """

        constraint = [int(self.splitted_line[0]), int(
            self.splitted_line[1]), int(self.splitted_line[2])]

        if constraint[0] > constraint[2]:

            constraint = [constraint[2], constraint[1], constraint[0]]

        if len(self.splitted_line) >= 4:

            ideal_value = float(self.splitted_line[3])

        else:

            ideal_value = None

        self.angles.append(constraint)

        self.ideal_angles.append(ideal_value)

    def get_dihedral_constraint(self):
        """

        Reads in the dihedral constraints. 

        Returns:

            np.ndarray: dihedral constraints

        """

        constraint = [int(self.splitted_line[0]), int(self.splitted_line[1]), int(
            self.splitted_line[2]), int(self.splitted_line[3])]

        if constraint[0] > constraint[3]:

            constraint = [constraint[3], constraint[2],
                          constraint[1], constraint[0]]

        if len(self.splitted_line) >= 5:

            ideal_value = float(self.splitted_line[4])

        else:

            ideal_value = None

        self.dihedrals.append(constraint)

        self.ideal_dihedrals.append(ideal_value)

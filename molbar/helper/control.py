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
            self.bonds_control = []
            self.ideal_bonds_control = []
            self.angles_control = []
            self.ideal_angles_control = []
            self.dihedrals_control = []
            self.ideal_dihedrals_control = []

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
                            self.get_bond_constraint_control()
                        elif "angle" in line:
                            self.get_angle_constraint_control()
                        elif "dihedral" in line:
                            self.get_dihedral_constraint_control()
                        else:
                            raise NotControlFormat(self._path)
                    except:
                        raise NotControlFormat(self._path)

                if "$constrain" in line:
                    start = True

        constraints = {
            "bonds": self.bonds_control,
            "ideal_bonds": self.ideal_bonds_control,
            "angles": self.angles_control,
            "ideal_angles": self.ideal_angles_control,
            "dihedrals": self.dihedrals_control,
            "ideal_dihedrals": self.ideal_dihedrals_control
        }

        return constraints

    def get_bond_constraint_control(self):
        """

        Reads in the bond constraints. 

        Returns:

            np.ndarray: bond constraints

        """

        constraint = sorted([int(self.splitted_line[0])-1, int(self.splitted_line[1])-1])

        ideal_value = float(self.splitted_line[2])

        self.bonds_control.append(constraint)

        self.ideal_bonds_control.append(ideal_value)

    def get_angle_constraint_control(self):
        """

        Reads in the angle constraints. 

        Returns:

            np.ndarray: angle constraints

        """

        constraint = [int(self.splitted_line[0])-1, int(
            self.splitted_line[1])-1, int(self.splitted_line[2])-1]

        if constraint[0] > constraint[2]:

            constraint = [constraint[2], constraint[1], constraint[0]]

        ideal_value = float(self.splitted_line[3])

        self.angles_control.append(constraint)

        self.ideal_angles_control.append(ideal_value)

    def get_dihedral_constraint_control(self):
        """

        Reads in the dihedral constraints. 

        Returns:

            np.ndarray: dihedral constraints

        """

        constraint = [int(self.splitted_line[0])-1, int(self.splitted_line[1])-1, int(
            self.splitted_line[2])-1, int(self.splitted_line[3])-1]

        if constraint[0] > constraint[3]:

            constraint = [constraint[3], constraint[2],
                          constraint[1], constraint[0]]


        ideal_value = float(self.splitted_line[4])

        self.dihedrals_control.append(constraint)

        self.ideal_dihedrals_control.append(ideal_value)

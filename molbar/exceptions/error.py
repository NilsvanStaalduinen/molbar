import sys

class MolBarGenerationError(Exception):
    """
    MolBarGenerationError, Exception, when Molbar could not be generated for specific file.

    Args:
        file(str): path to file
    """    

    def __init__ (self, file, *args):
        
        self.file = file
        if args:
            self.message = args[0]
        else:
            self.message = None

    def __str__(self):
        if self.message:
            return 'MolBarGenerationError, {0} '.format(self.message)
        else:
            return 'MolBarGenerationError, MolBar could not be generated for file {0}.'.format(self.file)


class XYZNotFound(Exception):
    """
    NotXYZFormat, Exception, file with cartesian coordinates was not found.

    Args:
        file(str): path to file
    """    

    def __init__ (self, file, *args):
        
        self.file = file
        if args:
            self.message = args[0]
        else:
            self.message = None

    def __str__(self):
        if self.message:
            return 'XYZNotFound, {0} '.format(self.message)
        else:
            return 'XYZNotFound, File {0} does not exist.'.format(self.file)


class NotXYZFormat(Exception):
    """
    NotXYZFormat, Exception, when Molbar could not be generated for specific file due to input file format not as .xyz.

    Args:
        file(str): path to file
    """    

    def __init__ (self, file, *args):
        
        self.file = file
        if args:
            self.message = args[0]
        else:
            self.message = None

    def __str__(self):
        if self.message:
            return 'NotXYZFormat, {0} '.format(self.message)
        else:
            return 'NotXYZFormat, MolBar could not be generated for file {0} as input file is not a .xyz!'.format(self.file)

class UnusualValence(Exception):
    """
    UnusualValence, Exception, when unsual valence is used for certain atom.

    Args:
        i(int): atomic index
        atom(str): element
        valence(int): valence of ith atom
    """    

    def __init__ (self, path, i: int, atom: str, valence: int, *args):
        
        self.path = path
        self._i = i + 1
        self._atom = atom
        self._valence = valence

    def __str__(self):

        return f'Warning for molecule {self.path}: Unsual valence excepted for atom {self._i} ({self._atom}): valence of {self._valence} '

class AtomNotAdjacent(Exception):
    """
    AtomNotAdjacent, Exception, when jth atom determining direction of path in ring is not adjacent to ith atom in cis/trans determination.

    Args:
        i(int): atomic index
        atom(str): element
        valence(int): valence of ith atom
    """    

    def __init__ (self, i: int, j: int, ring: list, *args):
        
        self._i = i+1
        self._j = j+1
        self._ring = [str(x+1) for x in ring]

    def __str__(self):

        return f'Warning for molecule {sys.argv[1]}: Atom {self._j} is not adjacent to {self._i} in ring ({" ".join(self._ring)}): Might cause a false cis/trans determination for atom {self._i}.'

class FailedGFN2Calculation(Exception):
    """
    FailedXTBCalculation, Exception, when GFN2-xTB calculation for bond order determination was not carried out successfully.

    Args:
        i(int): atomic index
        atom(str): element
        valence(int): valence of ith atom
    """    

    def __init__ (self, path):
        
        self.path = path

    def __str__(self):

        return f'Warning for molecule {self.path}:  Failed xTB calculation, bond order detection using a shaky method instead...'

class FailedGFN0Calculation(Exception):
    """
    FailedXTBCalculation, Exception, when GFN0-xTB calculation for bond order determination was not carried out successfully.

    Args:
        i(int): atomic index
        atom(str): element
        valence(int): valence of ith atom
    """    

    def __init__ (self, path):
        
        self.path = path

    def __str__(self):

        return f'Warning for molecule {self.path}:  Failed GFN0-xTB calculation, trying bond order detection using GFN2-xTB instead...'

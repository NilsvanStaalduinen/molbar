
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

class UnusualValence(Exception):
    """
    UnusualValence, Exception, when unsual valence is used for certain atom.

    Args:
        i(int): atomic index
        atom(str): element
        valence(int): valence of ith atom
    """    

    def __init__ (self, i: int, atom: str, valence: int, *args):
        
        self._i = i
        self._atom = atom
        self._valence = valence

    def __str__(self):

            return f'Warning: Unsual valence excepted for atom {self._i} ({self._atom}): valence of {self._valence} '

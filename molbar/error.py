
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
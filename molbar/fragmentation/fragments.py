
from molbar.fragmentation.fragmentation import Fragmentation
from molbar.fragmentation.fragment_properties import FragProperties

class Fragments(Fragmentation,FragProperties):

    def __init__(self):
        # Initialize the fragmentation object and its attributes.

        Fragmentation.__init__(self)
        
        FragProperties.__init__(self)
        
    def define_fragments(self) -> None:

        """
        Define the fragments of the molecule.
        """

        # Cut the molecule into fragments and generate constraints for it.
        self.cut_molecule()

        # Define the fragment proprties such as reranked atomic priorities in the fragment.
        self.define_fragment_properties()

        


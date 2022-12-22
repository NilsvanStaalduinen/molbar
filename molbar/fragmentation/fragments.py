
import numpy as np
from molbar.fragmentation.fragmentation import Fragmentation
from molbar.fragmentation.fragment_properties import FragProperties


class Fragments(Fragmentation,FragProperties):

    def __init__(self) -> None:

        Fragmentation.__init__(self)
        
        FragProperties.__init__(self)

        


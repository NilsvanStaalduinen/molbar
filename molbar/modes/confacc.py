from molbar.io.xyzfile import XYZ
from molbar.graph.odgraph import ODGraph
from molbar.properties.priorities import Priorities

class ConfAcc(XYZ, ODGraph, Priorities):

    def __init__(self) -> None:

        XYZ.__init__(self,self.file)

        ODGraph.__init__(self)

        Priorities.__init__(self)

    



            

       

        
        
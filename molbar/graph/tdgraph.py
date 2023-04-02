from molbar.graph.odgraph import ODGraph
from molbar.vsper.vsepr import VSEPR
from molbar.vsper.angles import Angles
from molbar.vsper.repulsion import Repulsion

class TDGraph(ODGraph, VSEPR, Angles, Repulsion):

    def __init__(self):
        """
        Initializes the TDGraph object and its attributes.
        """
        
        Repulsion.__init__(self)

    def define_TDgraph(self) -> None:
        """
        Defines the trhee-dimensional molecular graph of the molecule including one-dimensional graph, VSEPR geometry, angle constraints and repulsion constraints.
        """
        # Define the one-dimensional molecular graph of the molecule.

        self.define_molecular_graph()
        # Define the VSEPR geometry each atom in the molecule.
        self.classify_vsepr_geometries()
        # Define the angle constraints for each atom in the molecule according to the VSEPR geometry.
        self.get_angle_constraints()
        # Define the repulsion constraints for each atom in the molecule.
        self.add_repulsion_constraints()

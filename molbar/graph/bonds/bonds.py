import numpy as np
from molbar.graph.bonds.bond_order_detection import BondOrderDetection
from molbar.graph.bonds.unsaturated_fragmentation import UnsaturatedFragmentation


class Bonds(UnsaturatedFragmentation):

    def __init__(self) -> None:
        """
        Determines the bonding nature in the molecule wether two atoms form a single, double or triple bond. 
        """

        self.single_bonds = []

        self.double_bonds = []

        self.triple_bonds = []

        self.get_unsaturated_fragments()

        self.collect_bond_orders()

        self.del_bonds_variables()

    def del_bonds_variables(self):

        del self.unsaturated_fragments
        
    def get_unsaturated_fragments(self):

        UnsaturatedFragmentation.__init__(self)

    def collect_bond_orders(self):

        for fragment in self.unsaturated_fragments:

            Detector = BondOrderDetection(fragment, self.cn_matrix, self.atoms)

            sb = Detector.single_bonds

            db = Detector.double_bonds

            tb = Detector.triple_bonds

            self.single_bonds += sb

            self.double_bonds += db

            self.triple_bonds += tb

    def check_atom_in_multibond(self, atom):

        for double_bond in self.double_bonds:

            if atom in double_bond:

                return True
        
        for triple_bond in self.triple_bonds:

            if atom in triple_bond:

                return True

        return False









    

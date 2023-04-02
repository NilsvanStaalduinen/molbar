from molbar.idealization.fragment_cat import FragmentCat

class Categorization(FragmentCat):
    """
    Class for categorizing fragments based on energy and conformational differences
    """

    def __init__(self) -> None:
        """
        Initializes instance variables for storing categorization results
        """
        self.absconf_indices = []  # absolute configuration indices of fragments
        self.relconf_indices = []  # relative indices of fragments
        self.convergence_types = []  # convergence types for each fragment
        self.final_energies = []  # final energy for each fragment after idealization
        self.final_geometries = []  # final geometry for each fragment after idealization
        self.fragment_bonds = []  # bond values for each fragment
        self.fragment_angles = []  # angle values for each fragment
        self.fragment_dihedrals = []  # dihedral values for each fragment
        self.fragment_repulsion = []  # repulsion energy for each fragment

    def categorize_fragments(self):
        """
        Categorizes fragments based on absolute and relative configuration after idealization
        """
        for i, core_atoms in enumerate(self.fragment_indices):
            self.categorize_fragment(i, core_atoms)  # Calls parent class method to categorize current fragment


            

 
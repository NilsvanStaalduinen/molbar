import numpy as np
from scipy.stats import rankdata
from .local_chiral_geometry import LocalChiralGeometry
from molecules.molecular_graph import MolecularGraph
from molecules.molecule import Molecule
from geometrical_object.rank import Rank
from geometrical_object.zmatrix import Geometry_in_ZMatrix
from geometrical_object.xyz import Geometry_in_XYZ
import itertools


atomic_masses = {'H' : 1.008, 'D' : 1.008,'He' : 4.003, 'Li' : 6.941, 'Be' : 9.012,\
                 'B' : 10.811, 'C' : 12.011, 'N' : 14.007, 'O' : 15.999,\
                 'F' : 18.998, 'Ne' : 20.180, 'Na' : 22.990, 'Mg' : 24.305,\
                 'Al' : 26.982, 'Si' : 28.086, 'P' : 30.974, 'S' : 32.066,\
                 'Cl' : 35.453, 'Ar' : 39.948, 'K' : 39.098, 'Ca' : 40.078,\
                 'Sc' : 44.956, 'Ti' : 47.867, 'V' : 50.942, 'Cr' : 51.996,\
                 'Mn' : 54.938, 'Fe' : 55.845, 'Co' : 58.933, 'Ni' : 58.693,\
                 'Cu' : 63.546, 'Zn' : 65.38, 'Ga' : 69.723, 'Ge' : 72.631,\
                 'As' : 74.922, 'Se' : 78.971, 'Br' : 79.904, 'Kr' : 84.798,\
                 'Rb' : 84.468, 'Sr' : 87.62, 'Y' : 88.906, 'Zr' : 91.224,\
                 'Nb' : 92.906, 'Mo' : 95.95, 'Tc' : 98.907, 'Ru' : 101.07,\
                 'Rh' : 102.906, 'Pd' : 106.42, 'Ag' : 107.868, 'Cd' : 112.414,\
                 'In' : 114.818, 'Sn' : 118.711, 'Sb' : 121.760, 'Te' : 126.7,\
                 'I' : 126.904, 'Xe' : 131.294, 'Cs' : 132.905, 'Ba' : 137.328,\
                 'La' : 138.905, 'Ce' : 140.116, 'Pr' : 140.908, 'Nd' : 144.243,\
                 'Pm' : 144.913, 'Sm' : 150.36, 'Eu' : 151.964, 'Gd' : 157.25,\
                 'Tb' : 158.925, 'Dy': 162.500, 'Ho' : 164.930, 'Er' : 167.259,\
                 'Tm' : 168.934, 'Yb' : 173.055, 'Lu' : 174.967, 'Hf' : 178.49,\
                 'Ta' : 180.948, 'W' : 183.84, 'Re' : 186.207, 'Os' : 190.23,\
                 'Ir' : 192.217, 'Pt' : 195.085, 'Au' : 196.967, 'Hg' : 200.592,\
                 'Tl' : 204.383, 'Pb' : 207.2, 'Bi' : 208.980, 'Po' : 208.982,\
                 'At' : 209.987, 'Rn' : 222.081, 'Fr' : 223.020, 'Ra' : 226.025,\
                 'Ac' : 227.028, 'Th' : 232.038, 'Pa' : 231.036, 'U' : 238.029,}

    
ideal_angles = {
        "linear_cn1": {"angles": [], "dihedral": []},
        "linear_cn2": {"angles": [180.0], "dihedral": []},
        "bent": {"angles": [120.0], "dihedral": []},
        "octahedral": {"angles": [90.0], "dihedral": [90.0, -90.0, 180]},
        "seesaw": {"angles": [90.0], "dihedral": [120.0, -120.0, 180.0]},
        "square_planar": {"angles": [90.0, 180.0, -90.0], "dihedral": []},
        "square_pyramidal": {"angles": [90.], "dihedral": [90.0, -90.0, 180.0]},
        "t_shaped": {"angles": [90.], "dihedral": [90.0, -90.0]},
        "t_shaped": {"angles": [90.], "dihedral": [90.0, -90.0]},
        "tetrahedral": {"angles": [109.47], "dihedral": [120.0, -120.0]},
        "trigonal_bipyramidal": {"angles": [90.0, 120.0], "dihedral": [120.0, -120.0, 90.0, -90.0]},
        "trigonal_planar": {"angles": [120.0], "dihedral": [180.0]},
        "trigonal_pyramidal": {"angles": [109.47], "dihedral": [-120.0, 120.0]},
    }


class Chirality:
    """
    Class to represent the chirality of a molecule.

    Args:
        _chiral_molecule (Molecule): Molecule object to calculate the barcode for.

    Method:
        rank_bonded_groups(center_atoms: list, bonded_to_center_atoms: list, Return_Only_Maximum_Mass_Sphere = False): Calculates the summed mass spheres around an the center atoms.
        prioritise_mass_spheres(summed_mass_spheres: list): Prioritise mass spheres.
        prioritise(rank_matrix: np.ndarray): Priotise groups based on rank matrix.
        detect_cis_trans(partner: list, bonding_to_ith_atom: list, bonding_to_jth_atom: list, Return_Rank = False): Calculates cis/trans index for two atoms. 
    """    

    def __init__(self, chiral_molecule: Molecule):
        """
        Constructs all the necassary attributes for the Chirality object.

        Args:
            chiral_molecule (Molecule): Molecule object to calculate the barcode for.
        """        

        self._chiral_molecule = chiral_molecule


    def get_mass_spheres(self, mass_sphere_graph: MolecularGraph, bonded_atoms: list) -> list:
        """
        Calculates the summed mass_spheres starting from the bonded_atoms.

        Args:
            mass_sphere_graph (MolecularGraph): molecular graph object
            bonded_atoms (list): atomic indices of starting atoms

        Returns:
            list: summed mass spheres
        """        

        mass_spheres_of_bonded_atoms = []

        for j in bonded_atoms:

            distances = mass_sphere_graph.calc_graph_distance(j)

            atomic_spheres = [[key for key in distances if distances[key] == value] for value in set(distances.values()) if value != 9999999]

            mass_spheres = []

            for i in range(len(atomic_spheres)):

                mass_sphere = []

                if i == 0:

                    mass_sphere.append(atomic_masses[self._chiral_molecule.elements[atomic_spheres[i][0]]])

                if i > 0:

                    for k in atomic_spheres[i]:

                        k_bonded_to = set(self._chiral_molecule.graph[k])

                        previous_atomic_sphere = set(atomic_spheres[i-1])

                        bonding_partner_in_previous_atomic_sphere = list(k_bonded_to.intersection(previous_atomic_sphere))[0]

                        atomic_mass = atomic_masses[self._chiral_molecule.elements[k]]

                        bond_order = self._chiral_molecule.bo_matrix[k, bonding_partner_in_previous_atomic_sphere]

                        for n in range(bond_order):

                            mass_sphere.append(atomic_mass)

                mass_spheres.append(sorted(mass_sphere, reverse=True))
            
            mass_spheres_of_bonded_atoms.append(mass_spheres)

        max_number_of_spheres = 0

        for spheres in mass_spheres_of_bonded_atoms:

            max_number_of_spheres = max(max_number_of_spheres, len(spheres))

        for spheres in mass_spheres_of_bonded_atoms:

            spheres += [[0]] * (max_number_of_spheres - len(spheres))

        max_number_of_atoms_in_spheres = []

        for n in range(max_number_of_spheres):

            max_number_of_atoms_in_nth_sphere = 0

            for spheres in mass_spheres_of_bonded_atoms:

                max_number_of_atoms_in_nth_sphere = max(max_number_of_atoms_in_nth_sphere, len(spheres[n]))

            max_number_of_atoms_in_spheres.append(max_number_of_atoms_in_nth_sphere)

        cleaned_mass_spheres_of_bonded_atoms = []

        for k in range(len(bonded_atoms)):

            cleaned_mass_spheres_of_bonded_atom = []

            for n in range(max_number_of_spheres):
            
                cleaned_mass_spheres_of_bonded_atom.append(mass_spheres_of_bonded_atoms[k][n] + [0] * (max_number_of_atoms_in_spheres[n] - len(mass_spheres_of_bonded_atoms[k][n])))

            flat_list = [item for sublist in cleaned_mass_spheres_of_bonded_atom for item in sublist]

            cleaned_mass_spheres_of_bonded_atoms.append(flat_list)
        
        return cleaned_mass_spheres_of_bonded_atoms

    def rank_bonded_groups(self, center_atoms: list, bonded_to_center_atoms: list) -> list:
        """
        Calculates the summed mass spheres around an the center atoms.

        Args:
            center_atoms (list): atomic indices of center atoms.
            bonded_to_ith_atom (list): list of atomic indices of atoms bonded to center atoms.
            Return_Only_Maximum_Mass_Sphere (bool, optional): if true maximum mass spheres is returned. Defaults to False.

        Returns:
            list: rank indices of the groups bonded to the center atoms.
        """        

        filtered_graph = MolecularGraph(self._chiral_molecule.graph).without_certain_atoms(center_atoms)
        
        graph_for_mass_spheres = MolecularGraph(filtered_graph)

        mass_spheres = self.get_mass_spheres(graph_for_mass_spheres, bonded_to_center_atoms)

        final_rank = self.prioritise_mass_spheres(mass_spheres)

        return final_rank


    def prioritise_mass_spheres(self, summed_mass_spheres: list) -> list:
        """
        Prioritise mass spheres.

        Args:
            summed_mass_spheres (list): summed mass spheres 

        Returns:
           list: final ranks of groups bonded to center atoms
        """

        ranks_of_spheres = np.array(rankdata(summed_mass_spheres, method="min", axis=0))
 
        final_rank = Rank(ranks_of_spheres).rank

        return final_rank

        
    def detect_cis_trans(self, partner: list, bonding_to_ith_atom: list, bonding_to_jth_atom: list, Return_Rank = False) -> list:
        """
        Calculates cis/trans index for two atoms. 

        Args:
            partner (list): list of two atomic indices to calculate the cis/trans index for.
            bonding_to_ith_atom (list): list of atomic indices that form a bond with ith atom. 
            bonding_to_jth_atom (list): list of atomic indices that form a bond with jth atom. 
            Return_Rank (bool, optional): If true, final rank of groups bonded to partner atom is returned. Defaults to False.

        Returns:
            list: list of chirality index an final rank, if Return_Rank is True. 
        """        

        indices = np.concatenate((bonding_to_ith_atom, bonding_to_jth_atom))

        local_geometry = self._chiral_molecule.geometry[np.concatenate((partner, indices))]

        self.rank = self.rank_bonded_groups(partner, indices)

        return_values = []

        if (len(set(self.rank[:2])) == 2) and (len(set(self.rank[2:])) == 2):

            mapped_rank = LocalChiralGeometry(local_geometry, self.rank).get_mapped_rank()

            if mapped_rank[1] > mapped_rank[3]:

                return_values.append(-1)

            else:
                
                return_values.append(1)

            #print(self.rank, mapped_rank)
                
            #ranked_geometry = Geometry_in_ZMatrix(["X", "X", "X", "X", "X"], [1, 1, 1, 1, 1] , [1], [2 ,3, 4], [90]*3, [2, 3], [120, 180]).write_xyz()

            #print(Molecule(ranked_geometry, ["C", "H", "H", "H", "H"], 5).calculate_chirality_index())

            #return_values.append(Molecule(ranked_geometry, ["C", "H", "H", "H", "H"], 5).calculate_chirality_index())

        else:

            return_values.append(0)

        if Return_Rank == True:

            return_values.append(self.rank)

        return return_values

if __name__ == "__main__":

    pass


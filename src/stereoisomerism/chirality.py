import numpy as np
from scipy.stats import rankdata
from .local_chiral_geometry import LocalChiralGeometry
from molecules.molecular_graph import MolecularGraph
from molecules.molecule import Molecule
from geometrical_object.rank import Rank
from geometrical_object.zmatrix import Geometry_in_ZMatrix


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


    def rank_bonded_groups(self, center_atoms: list, bonded_to_center_atoms: list, Return_Only_Maximum_Mass_Sphere = False) -> list:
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

        summed_mass_spheres = []

        for j in bonded_to_center_atoms:

            distances = graph_for_mass_spheres.calc_graph_distance(j)

            mass_spheres = [[atomic_masses[self._chiral_molecule.elements[key]] for key in distances if distances[key] == value] for value in set(distances.values()) if value != 9999999]
            
            summed_mass_sphere = []

            for k in range(len(mass_spheres)):

                if k == 0:

                    summed_mass_sphere.append(np.sum(mass_spheres[k])) 

                else:

                    summed_mass_sphere.append(summed_mass_sphere[k-1] + np.sum(mass_spheres[k]))

            summed_mass_spheres.append([round(x,1) for x in summed_mass_sphere])

        final_rank = self.prioritise_mass_spheres(summed_mass_spheres)

        if Return_Only_Maximum_Mass_Sphere == False:

            return final_rank

        else:

            return summed_mass_spheres[np.argmax(final_rank)]


    def prioritise_mass_spheres(self, summed_mass_spheres: list) -> list:
        """
        Prioritise mass spheres.

        Args:
            summed_mass_spheres (list): summed mass spheres 

        Returns:
           list: final ranks of groups bonded to center atoms
        """        

        pad = len(max(summed_mass_spheres, key=len))
        
        priorities = [i + [0]*(pad-len(i)) for i in summed_mass_spheres]
                    
        ranks_of_spheres = np.array(rankdata(priorities, method="min", axis=0))

        ranks_transposed = ranks_of_spheres.T

        return self.prioritise(ranks_transposed)

        
    def prioritise(self, rank_matrix: np.ndarray) -> list:
        """
        Priotise groups based on rank matrix.

        Args:
            rank_matrix (np.ndarray): each row ranks the nth mass sphere around each atom bonding to the ith center atom

        Returns:
            list: final ranks of groups bonded to center atoms
        """        

        ranks = rank_matrix[0]

        for n in range(1, np.shape(rank_matrix)[0]):

            duplicates, duplicate_indices = Rank(ranks).get_duplicates()

            if len(duplicates) >= 1:

                desired_ranks = [list(range(duplicate, duplicate+len(index))) for duplicate, index in zip(duplicates, duplicate_indices)]
                
                for desired_rank, index in zip(desired_ranks, duplicate_indices):

                    rank_in_nth_sphere = rank_matrix[n][index]

                    uniques_indices = Rank(rank_in_nth_sphere).get_uniques()

                    indices_still_existing_duplicates  = [i for i in range(len(rank_in_nth_sphere)) if i not in uniques_indices]

                    sorted_indices_nth_sphere = np.argsort(rank_in_nth_sphere)
                    
                    index_desired_rank = [list(np.where(sorted_indices_nth_sphere == unique)[0])[0] for unique in  uniques_indices]

                    updated_rank = np.array(desired_rank)[index_desired_rank]

                    ranks[index[uniques_indices]] = updated_rank

                    new_expected_rank = [rank for rank in desired_rank if rank not in updated_rank]
                    
                    ranks[index[indices_still_existing_duplicates]] = np.min(new_expected_rank)

            else:
                break

        return ranks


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
                
            ranked_geometry = Geometry_in_ZMatrix(["X", "X", "X", "X", "X"], [1, 1, 1, 1, 1] , mapped_rank, [2 ,3, 4], [90]*3, [2, 3], [120, 180]).write_xyz()

            return_values.append(Molecule(ranked_geometry, ["C", "H", "H", "H", "H"], 5).calculate_chirality_index())

        else:

            return_values.append(0)

        if Return_Rank == True:

            return_values.append(self.rank)

        return return_values

if __name__ == "__main__":

    pass


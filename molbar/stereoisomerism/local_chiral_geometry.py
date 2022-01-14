import numpy as np
from geometrical_object.vector import Vector

class LocalChiralGeometry:
    """
    Class that represents a local chiral geometry for cis/trans detection,
    based on two center atoms and four groups bonded to those center atoms.
    
    Args:
        _local_chiral_geometry (np.ndarray): cartesian coordinates of the local chiral part of the molecule 
        _local_rank (list): rank for groups bonded to center atom. 

    Methods:
        get_indices_with_lowest_ranked_group(): Determine the group with lowest rank in local geometry 
        as well other groups bonded to the same atom and opposite groups.
        calculate_dihedral_deviations(): Calculates the dihedrals of all groups and their deviations from ideal values (0° and 180°).
        get_mapped_rank(): Reorders the ranks of the groups in order to map the geometry to a seesaw geometry for cis/trans detection.
    """    

    def __init__(self, local_chiral_geometry: np.ndarray, local_rank: list) -> None:
        """
        Constructs all the necassary attributes for the LocalChiralGeometry object.

        Args:
            local_chiral_geometry (np.ndarray): cartesian coordinates of the local chiral part of the molecule 
            local_rank (list): rank for groups bonded to center atom. 
        """        
        
        self._local_chiral_geometry = local_chiral_geometry

        self._local_rank = local_rank


    def get_indices_with_lowest_ranked_group(self) -> None:

        """
        Determine the group with lowest rank in local geometry as well other groups bonded to the same atom
        and opposite groups.
        """        
        

        _, self._lowest_ranked_group = min((val, idx) for (idx, val) in enumerate(self._local_rank))

        if self._lowest_ranked_group <= 1:

            self._indices_with_lowest_ranked_group = np.array([0, 1])

            self._indices_with_higher_ranked_group = np.array([2, 3])
                
        else: 

            self._indices_with_lowest_ranked_group = np.array([2, 3])

            self._indices_with_higher_ranked_group = np.array([0, 1])

        self._not_lowest_ranked_group = self._indices_with_lowest_ranked_group[self._indices_with_lowest_ranked_group != self._lowest_ranked_group][0]
   
    def calculate_dihedral_deviations(self) -> None:
        """
        Calculates the dihedrals of all groups and their deviations from ideal values (0° and 180°).
        """        

        dihedrals = []

        for idx in self._indices_with_higher_ranked_group:
                    
            dihedrals.append((idx, Vector(self._local_chiral_geometry[self._lowest_ranked_group+2], self._local_chiral_geometry[0], self._local_chiral_geometry[1], self._local_chiral_geometry[idx+2]).calculate_dihedral()))

            dihedrals.append((idx, Vector(self._local_chiral_geometry[self._not_lowest_ranked_group+2], self._local_chiral_geometry[0], self._local_chiral_geometry[1], self._local_chiral_geometry[idx+2]).calculate_dihedral()))

        deviation_from_ideal_dihedral = []

        for dihedral in dihedrals:

            deviation_from_ideal_dihedral.append((dihedral[0], np.abs(np.abs(dihedral[1])-0)))

            deviation_from_ideal_dihedral.append((dihedral[0], np.abs(np.abs(dihedral[1])-180)))

        self._deviation_from_ideal_dihedral = deviation_from_ideal_dihedral


    def get_mapped_rank(self) -> list:
        """
        Reorders the ranks of the groups in order to map the geometry to a seesaw geometry for cis/trans detection.

        Returns:
            list: reorderd list of rank indices.
        """        

        self.get_indices_with_lowest_ranked_group()

        self.calculate_dihedral_deviations()
                
        minimal_dihedral_deviation, index_of_minimal_dihedral_deviation = min((np.abs(val), idx) for (idx, val) in self._deviation_from_ideal_dihedral)

        index_of_maximal_dihedral_deviation = [x for x in self._indices_with_higher_ranked_group if x != index_of_minimal_dihedral_deviation][0]

        minimal_deviation_index = self._deviation_from_ideal_dihedral.index((index_of_minimal_dihedral_deviation, minimal_dihedral_deviation))

        if int((minimal_deviation_index+1)/2) % 2 != 0:

            mapped_rank = [self._local_rank[self._lowest_ranked_group], self._local_rank[index_of_maximal_dihedral_deviation], self._local_rank[self._not_lowest_ranked_group], self._local_rank[index_of_minimal_dihedral_deviation]]

        else:

            mapped_rank = [self._local_rank[self._lowest_ranked_group], self._local_rank[index_of_minimal_dihedral_deviation],  self._local_rank[self._not_lowest_ranked_group], self._local_rank[index_of_maximal_dihedral_deviation]]

        return mapped_rank
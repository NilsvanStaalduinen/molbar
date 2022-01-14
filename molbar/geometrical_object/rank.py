import numpy as np

class Rank:
    """
    A class to represent the prioritising of groups around a center atom.

    Args:

        _rank (list): ranking of groups around center atom.
        _sorted_rank (list): sorted ranking of groups around center atom. 
        _value (list): sorted unique elements of an array
        _count: the number of times each unique value comes up in the input array

    Method: 
        get_uniques(): Identifiying uniques in rank list.
        get_duplicate(): Identifiying duplicates in rank list.

    """
   

    def __init__(self, rank_matrix: list) -> None:
        """
        Constructs all the necassary attributes for the Rank object. 

        Args:
            rank_matrix (list): list representing the rank of groups.
        """        
        
        self._rank = rank_matrix

        indices_for_sorting = np.argsort(self._rank)

        self._sorted_rank = self._rank[indices_for_sorting]

        self._value, index_first_occurence, self._count = np.unique(self._sorted_rank, return_counts=True, return_index=True)

        self.splitted_indices = np.split(indices_for_sorting, index_first_occurence[1:])

        
    def get_uniques(self) -> list:
        """
        Identifiying uniques in rank list.

        Returns:
            list: unique ranks 
        """        

        splitted_indices = list(filter(lambda x: x.size == 1 , self.splitted_indices))

        if splitted_indices:

            return splitted_indices[0]

        else:

            return []

    def get_duplicates(self) -> tuple:
        """
        Identifiying duplicates in rank list.

        Returns:
           np.ndarray: duplicated ranks
           np.ndarray: indices of duplicates ranks
        """  

        splitted_indices = list(filter(lambda x: x.size > 1 , self.splitted_indices))

        values = self._value[self._count > 1]

        return values, splitted_indices


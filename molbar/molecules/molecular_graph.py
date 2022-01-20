from turtle import clear
import numpy as np
from queue import Queue

class MolecularGraph:
    """
    A class to represent the molecule as a graph.

    Args:
        _graph (dict): graph represanting the molecule
        _n_atoms (int): number of atoms in graph
        _number_of_cycle: number of found cycles in graph, is only non zero after using detect_cycle method.
        _visited: visited vertices in dfs algorithm
        _parent: parent indices for dfs algorithm
        _cycle: cycle marker

    Methods: 
        without_certain_atoms(centers: list): Removes center atoms and any connection to the center atoms in graph.
        calc_graph_distance_matrix(): Calculating the graph distances between two nodes in the graph represented
                                    as a matrix with entries as distances between ith and jth node.
        calc_graph_distance(self, j: int): Calculating the graph distances from the jth atom to all other atoms in graph.
        detect_unique_cycle(self): Detecting all unique cycles in molecular graph.
        detect_cycle(starting_vertex: int, parent_vertex: int): Detecting cycles in molecular graph.
        dfs(vertex: int, parent: int): Using Depth-First-Search (DFS) algorithm for detecting cycles in graph/molecule.
    """    

    def __init__(self, graph: dict) -> None:
        """
        Constructs all the necassary attributes for the MolecularGraph object. 

        Args:
            graph (dict): graph represanting the molecule
        """        
        
        self._graph = graph

        self._n_atoms = len(graph)

        self._number_of_cycle = 0

        self._visited = [0] * self._n_atoms

        self._parents = [0] * self._n_atoms

        self._cycle = [0] * self._n_atoms


    def without_certain_atoms(self, centers: list) -> dict:
        """
        Removes center atoms and any connection to the center atoms in graph. 

        Args:
            centers (list): atomic indices of center atoms, that should be removed. 

        Returns:
            dict: graph representing the atoms that are connected without any 
            connection to the center atoms
        """        

        return {j: [x for x in self._graph[j] if x not in centers] if (j not in centers) else [] for j in range(self._n_atoms)}


    def calc_graph_distance_matrix(self) -> np.ndarray:
        """
        Calculating the graph distances between two nodes in the graph represented
        as a matrix with entries as distances between ith and jth node.

        Returns:
            np.ndarray: calculated gaph distances as a matrix
        """        

        matrix = np.zeros((self._n_atoms, self._n_atoms))

        for j in range(self._n_atoms):

            distance_to_j = self.calc_graph_distance(j)

            for i in range(self._n_atoms):

                if i > j:

                    dist_ij = distance_to_j[i]

                    matrix[i, j] = dist_ij

                    matrix[j, i] = dist_ij

        return matrix

    def calc_graph_distance(self, j: int) -> dict:
        """
        Calculating the graph distances from the jth atom to all other atoms in graph.

        Args:
            j (int): atomic index of jth atom

        Returns:
            dict: calculated distances in graph
        """  

        Q = Queue()

        distance = {k: 9999999 for k in self._graph.keys()}

        vistited_atoms = set()

        Q.put(j)

        vistited_atoms.update({j})

        while not Q.empty():

            atom = Q.get()

            if atom == j:

                distance[atom] = 0

            for u in self._graph[atom]:

                if u not in vistited_atoms:

                    if distance[u] > distance[atom] + 1:

                        distance[u] = distance[atom] + 1
                        
                    Q.put(u)

                    vistited_atoms.update({u})

        return distance

    def detect_unique_cycle(self) -> list:
        """
        Detecting all unique cycles in molecular graph.

        Returns:
            list: list of list of indices, each list represents one cycle
        """ 

        duplicate_cycles = []

        for i in range(self._n_atoms):

            if len(self._graph[i]) > 0:

                duplicate_cycles.append(self.detect_cycle(i, self._graph[i][0]))

        cycles = []

        for iteration in duplicate_cycles:

            for cycle in iteration:

                cycles.append(cycle)

        cycles = [list(item) for item in set(tuple(row) for row in cycles)]

        cycles.sort(key=len)

        for i in range(len(cycles)):

            for j in range(len(cycles)):

                if any(vertex in cycles[j] for vertex in cycles[i]):

                    cycles.append(list(set(np.concatenate((cycles[i], cycles[j])))))

        cycles = [list(item) for item in set(tuple(row) for row in cycles)]

        cycles.sort(key=len)

        subcycle = [False]*len(cycles)

        for i in range(len(cycles)):

            for j in range(len(cycles)):

                if (len(cycles[i]) < len(cycles[j])):

                    subcycle[i] = all(vertex in cycles[j] for vertex in cycles[i])

                if subcycle[i] == True:
                    break
         
        cleared_cycles =  [cycles[i] for i in range(len(subcycle)) if subcycle[i] == False]

        return [list(item) for item in set(tuple(cycle) for cycle in cleared_cycles)]

    def detect_cycle(self, starting_vertex: int, parent_vertex: int) -> list:
        """
        Detecting cycles in molecular graph.
        Args:
            starting_vertex (int): atomic index for atom where the algorithm starts
            parent_vertex (int): tomic index that is connected to starting_vertex

        Returns:
            list: list of markers for different cycles 
        """        

        self.__init__(self._graph)

        self.dfs(starting_vertex, parent_vertex)

        return [[i for i in range(len(self._cycle)) if self._cycle[i] == marker] for marker in set(self._cycle) if marker != 0]


    def dfs(self, vertex: int, parent: int) -> None:
        """
        Using Depth-First-Search (DFS) algorithm for detecting cycles in graph/molecule.

        Args:
            vertex (int): atomic index for atom where the algorithm starts
            parent (int): atomic index that is connected to starting_vertex
        """         

        if self._visited[vertex] == 2:

            return

        if self._visited[vertex] == 1:

            self._number_of_cycle += 1

            current_vertex = parent

            self._cycle[current_vertex] = self._number_of_cycle

            while current_vertex != vertex:

                current_vertex = self._parents[current_vertex]

                self._cycle[current_vertex] = self._number_of_cycle

            return

        self._parents[vertex] = parent

        self._visited[vertex] = 1


        for v in self._graph[vertex]:

            if v == self._parents[vertex]:

                continue

            self.dfs(v, vertex)


        self._visited[vertex] = 2 


if __name__ == "__main__":

    
    graph = [[1,5],[0,2], [1,3,6], [2,4,9], [3,5], [0,4], [2,7],[6, 8], [7,9], [3,8]]

    graph_dict = {i: graph[i] for i in range(len(graph))}

    print(MolecularGraph(graph_dict).detect_cycle(0, 1))
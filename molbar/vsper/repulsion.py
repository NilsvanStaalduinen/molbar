
class RepulsionConstraints:

    def __init__(self) -> None:

        self.repulsion_constraints = {}

        self.add_repulsion_constraints()

    def add_repulsion_constraints(self):

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                if (j > i) &  (self.distance_matrix[i,j] > 2):

                    if i in self.repulsion_constraints.keys():

                        self.repulsion_constraints[i] += [[j, 1000.0]]

                    else:

                        self.repulsion_constraints[i] = [[j, 1000.0]]
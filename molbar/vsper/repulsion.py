
class Repulsion:

    def __init__(self) -> None:

        self.repulsion = []

        self.q2 = 1e2

        self.add_repulsion_constraints()

    def add_repulsion_constraints(self):

        for i in range(self.n_atoms):

            for j in range(self.n_atoms):

                if (j > i):

                    self.repulsion.append([i, j])

        self.charges = [self.q2]*len(self.repulsion)

                

class Printer:

    def __init__(self, n_atoms, energy, geometry, atoms, path, update=False) -> None:

        self.n_atoms = n_atoms

        self.energy = energy
        
        self.geometry = geometry

        self.atoms = atoms

        self.path = path

        self.path = path 

        if update == True:

            self.edit_mode = "a"

        else:

            self.edit_mode = "w"


    def print(self):

        with open(self.path, "a") as output:

            print(self.n_atoms, file=output)
            print(self.energy, file=output)
            
            for j in range(self.n_atoms):

                print('{:<4s}\t{:>11.5f}\t{:>11.5f}\t{:>11.5f}'.format(self.atoms[j], self.geometry[j][0], self.geometry[j][1], self.geometry[j][2]), file=output)

from molbar.molecules.ideal_molecule import Ideal_Molecule
import numpy as np
from molbar.coordinates.vector import Vector


def test_do_nothing():
    pass


def test_order_molecule():

    geometry = np.array([[0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, -1.0]])

    atoms = np.array(["X"]*7)

    ideal_octaeder = Ideal_Molecule(7, atoms, geometry, "octahedral", np.array([1,2,3,4,5,6]))

    ordered_geometry = ideal_octaeder._geometry

    for i in range(2, 7):

        assert Vector(ordered_geometry[i], ordered_geometry[0], ordered_geometry[i-1]) != 180.0, "Still linear dependent geometry after ordering local molecule."

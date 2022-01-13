from geometry import *
import itertools
import os


n_atoms, lines = read_xyz(os.path.join(os.path.dirname(__file__), 'coord'))

geometry, elements = convert_xyz(lines)

geometry = np.array(geometry)

elements = np.array(elements)

indices = [i for i in range(len(elements)) if elements[i] == "H"]

new_elements = ["H", "F", "H", "F", "H", "F", "H", "F", "H", "F", "H", "F", "H", "F", "H", "F", "H", "F", "H", "F"]

elements[14:] = new_elements

combinations = list(itertools.product([0, 1], repeat=10))

isomers = []

for i, combi in zip(range(len(combinations)), combinations):

    old_geometry = geometry[:14].copy()

    new_geometry = geometry[14:].copy()

    for j in range(len(combi)):

        if combi[j] == 0:

            old_geometry = np.append(old_geometry, new_geometry[2*j])

            old_geometry = np.append(old_geometry, new_geometry[2*j+1])

        else:

            old_geometry = np.append(old_geometry, new_geometry[2*j+1])
            
            old_geometry = np.append(old_geometry, new_geometry[2*j])
   
    write_xyz_file(old_geometry.reshape(-1, 3), elements, os.path.join(os.path.dirname(__file__), str(i)+".xyz"))
    
    
                                
from geometry import *
import itertools


n_atoms, lines = read_xyz(os.path.join(os.path.dirname(__file__), 'coord'))

geometry, elements = convert_xyz(lines)

indices = [i for i in range(len(elements)) if elements[i] == "H"]

combinations = list(itertools.product(["H", "F", "Cl", "Br"], ["H", "F", "Cl", "Br"], ["H", "F", "Cl", "Br"], ["H", "F", "Cl", "Br"]))

isomers = []

filtered_combinations = []

for combi in combinations:
    if len(combi) == len(set(combi)):
        filtered_combinations.append(combi)

for i, combi in zip(range(len(filtered_combinations)), filtered_combinations):

    if len(combi) == len(set(combi)):

        print(combi)

        new_elements = elements.copy()
        
        new_elements[indices[0]] = combi[0]
        new_elements[indices[1]] = combi[1]
        new_elements[indices[2]] = combi[2]
        new_elements[indices[3]] = combi[3]

        write_xyz_file(geometry, new_elements, os.path.join(os.path.dirname(__file__), str(i)+".xyz"))
    
    
                                
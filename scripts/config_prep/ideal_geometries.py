from molbar.utils.vector import Vector
from ase.io import read
from os import listdir
import json
import numpy as np

if __name__ == "__main__":

    files = [file for file in listdir("geometries") if file.endswith(".xyz")]

    ideal_geometries = {}
    eigvals = []
    ideal_names = []

    with open("../../molbar/data/config.json", "r") as f:
        config = json.load(f)

    config["geometry"] = {}
    config["geometry"]["ideal_geometries"] = {}
    config["geometry"]["ideal_geometries_eigvals"] = []
    config["geometry"]["ideal_geometries_names"] = []

    with open("../../molbar/data/config.json", "w") as f:
        for file in files:
            atoms = read(f"geometries/{file}")
            geometry = atoms.get_positions()
            n_atoms = len(geometry)
            geometry = np.array([x - geometry[0] for x in geometry])
            geometry = np.array(
                [
                    1.5*(x / np.linalg.norm(x)) if i != 0 else [0.0, 0.0, 0.0]
                    for i, x in enumerate(geometry)
                ]
            )
            angles = []
            for i in range(1, n_atoms):
                for j in range(1, n_atoms):
                    if j > i:
                        nodes = [i, 0, j]
                        alpha = float(round(Vector(geometry[nodes]).calculate_angle()))
                        angles.append({"nodes": nodes, "angle": alpha})

            dihedrals = []

            for i in range(1, n_atoms):
                for j in range(1, n_atoms):
                    for k in range(1, n_atoms):
                        if (j != i) and (j != k) and (i != k):
                            nodes = [i, 0, j, k]
                            try:
                                theta = float(
                                    round(Vector(geometry[nodes]).calculate_dihedral())
                                )
                            except ValueError:
                                continue
                            if theta == -0.0:
                                dihedral = 0.0
                            dihedrals.append({"nodes": nodes, "dihedral": theta})

            ideal_geometries[file.replace(".xyz", "")] = {
                "coordinates": geometry.tolist(),
                "angles": angles,
                "dihedrals": dihedrals,
            }
            diff_vectors = geometry[:, np.newaxis, :] - geometry[np.newaxis, :, :]
            rij = np.sqrt(np.sum(diff_vectors ** 2, axis=2)) 
            eps = np.linalg.eigvalsh(rij).tolist()
            padded_eps = eps + [0.0]*(9 - len(eps))
            eigvals.append(padded_eps)
            ideal_names.append(file.replace(".xyz", ""))

        config["geometry"]["ideal_geometries"] = ideal_geometries
        config["geometry"]["ideal_geometries_eigvals"] = eigvals
        config["geometry"]["ideal_geometries_names"] = ideal_names
        json.dump(config, f, indent=4)
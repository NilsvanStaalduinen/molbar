import numpy as np

def get_inertia_tensor(coordinates, masses):
    Ixx = np.sum(masses*(coordinates[:,1]**2+coordinates[:,2]**2))
    Iyy = np.sum(masses*(coordinates[:,0]**2+coordinates[:,2]**2))
    Izz = np.sum(masses*(coordinates[:,0]**2+coordinates[:,1]**2))
    Ixy = -np.sum(masses*coordinates[:,0]*coordinates[:,1])
    Ixz = -np.sum(masses*coordinates[:,0]*coordinates[:,2])
    Iyz = -np.sum(masses*coordinates[:,1]*coordinates[:,2])

    inertia_tensor = np.array([[Ixx, Ixy, Ixz],
                                [Ixy, Iyy, Iyz],
                                [Ixz, Iyz, Izz]])
    return inertia_tensor

def trafo(coordinates, masses):
    centroid = np.average(coordinates, axis=0, weights=masses)
    coordinates -= centroid
    tensor = get_inertia_tensor(coordinates, masses)
    eps, C = np.linalg.eigh(tensor)
    C[:,0], C[:,2] = C[:,2], C[:,0]
    v1 = C[:,0]/np.linalg.norm(C[:,0])
    v2 = C[:,1]/np.linalg.norm(C[:,1])
    v3 = C[:,2]/np.linalg.norm(C[:,2])
    rot_mat = np.column_stack((v1, v2, v3))
    final_geometry = np.matmul(coordinates, rot_mat)
    return final_geometry

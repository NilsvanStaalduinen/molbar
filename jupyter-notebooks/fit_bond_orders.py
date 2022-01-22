import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pytest import param
from tqdm import tqdm


covalent_radii_per_element = {

        "H": 0.32, "D": 0.32, "He": 0.46, 
        "Li": 1.20, "Be": 0.94, "B": 0.77, "C": 0.75, "N": 0.71, "O": 0.63, "F": 0.64,"Ne": 0.67,
        "Na": 1.40, "Mg": 1.25, "Al": 1.13, "Si": 1.04, "P": 1.10, "S": 1.02, "Cl": 0.99, "Ar": 0.96, 
        "K": 1.76, "Ca": 1.54, "Br": 1.14
        
        }

def sigmoid_function(ri, rj, rij, d):

        exponent = -16*(d*(ri+rj)/rij-1)

        return round(1/(1+np.exp(exponent)))


def bond_order(r_covi, r_covj, r_ij, d):

    return sigmoid_function(r_covi, r_covj, r_ij, d) + sigmoid_function(r_covi, r_covj, r_ij, 4/3)


def loss_function(dff,c):

        predicted =  dff.apply(lambda x: bond_order(x.first_radius, x.second_radius, x.L2dist, c), axis=1)
        
        L = ((predicted- df["nbond"])**2).mean(axis=0)

        return L


def get_gradient(dfff, a, h):

    l1 = loss_function(dfff, a+h)

    l2 = loss_function(dfff, a-h)

    g = (l1 - l2)/h**2

    print(f"loss function +h: {l1}")
    print(f"loss function -h: {l2}")
    print(f"gradient: {g}")

    return g


if __name__=="__main__":

    df = pd.read_csv("train_bonds.csv")

    df = df[df["error"] == 0]

    df["first_atom"] = df["bond_type"].str[3]

    df["second_atom"] = df["bond_type"].str[4]

    df.loc[df["nbond"] == 1.5, "nbond"] = 2

    df["first_radius"] = df["first_atom"].apply(lambda x: covalent_radii_per_element[x])

    df["second_radius"] = df["second_atom"].apply(lambda x: covalent_radii_per_element[x])

    df = df[["first_radius", "second_radius", "L2dist", "nbond"]]

    df = df[df["nbond"] != 3]

    parameter = 0.915

    print(parameter)

    old_parameter = 2


    with open("paramter.out","w") as file:

        for n in tqdm(range(1000)):

                print("_______________", file=file)

                print(f"{n}th iteration", file=file)

                parameter += -0.01*get_gradient(df, parameter, 0.1)

                print(f"a = {parameter}", file=file)
                print(f"a = {parameter}")


                if np.abs(old_parameter-parameter) < 0.01:
                        
                        print(f"Done. Final loss function {loss_function(df, parameter)}")
                        break
                
                old_parameter = parameter





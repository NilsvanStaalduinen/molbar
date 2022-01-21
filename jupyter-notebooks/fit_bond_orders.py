import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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


def bond_order(r_covi, r_covj, r_ij, a,b,c):

    return sigmoid_function(r_covi, r_covj, r_ij, a) + sigmoid_function(r_covi, r_covj, r_ij, b) + sigmoid_function(r_covi, r_covj, r_ij, c)


def loss_function(dff,a,b,c, verbose = False):

        predicted =  dff.apply(lambda x: bond_order(x.first_radius, x.second_radius, x.L2dist, a, b, c), axis=1)

        L = np.linalg.norm(predicted-df["nbond"])
        
        if verbose == True:
                print("Loss function", L, file=file)

        return L


def get_gradient(dfff, a, b, c, h):

    return np.array([(loss_function(dfff, a+h, b, c, verbose=True) - loss_function(dfff, a-h, b, c))/h**2,  (loss_function(dfff, a, b+h, c) - loss_function(dfff, a, b-h, c))/h**2, (loss_function(dfff, a, b, c+h) - loss_function(dfff, a, b, c-h))/h**2])


if __name__=="__main__":

    df = pd.read_csv("train_bonds.csv")

    df = df[df["error"] == 0]

    df["first_atom"] = df["bond_type"].str[3]

    df["second_atom"] = df["bond_type"].str[4]

    df.loc[df["nbond"] == 1.5, "nbond"] = 2

    df["first_radius"] = df["first_atom"].apply(lambda x: covalent_radii_per_element[x])

    df["second_radius"] = df["second_atom"].apply(lambda x: covalent_radii_per_element[x])

    df = df[["first_radius", "second_radius", "L2dist", "nbond"]].iloc[:1000]


    parameter = np.array([7/6, 6/5, 4/3])

    with open("paramter.out","w") as file:

        for n in tqdm(range(2)):

                print("_______________", file=file)

                print(f"{n}th iteration", file=file)

                parameter += -0.01*get_gradient(df, parameter[0], parameter[1], parameter[2], 0.1)

                print(f"a = {parameter[0]}, b = {parameter[1]}, c = {parameter[2]}", file=file)






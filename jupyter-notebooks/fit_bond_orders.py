import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pytest import param
from tqdm import tqdm
from scipy.optimize import curve_fit
import scipy.optimize as optimize
import seaborn as sns


covalent_radii_per_element = {

        "H": 0.32, "D": 0.32, "He": 0.46, 
        "Li": 1.20, "Be": 0.94, "B": 0.77, "C": 0.75, "N": 0.71, "O": 0.63, "F": 0.64,"Ne": 0.67,
        "Na": 1.40, "Mg": 1.25, "Al": 1.13, "Si": 1.04, "P": 1.10, "S": 1.02, "Cl": 0.99, "Ar": 0.96, 
        "K": 1.76, "Ca": 1.54, "Br": 1.14
        
        }

def sigmoid_function(ri, rj, rij, d):

        exponent = -16*(d*(ri+rj)/rij-1)

        return 1/(1+np.exp(exponent))

# 0.9225, 0.85
def bond_order(c, integer = False):

        data = df[["first_radius", "second_radius", "L2dist"]].values
        
        r_covi = data[:, 0]
        r_covj = data[:,1]
        r_ij = data[:, 2]
        
        if integer == False:
                return sigmoid_function(r_covi, r_covj, r_ij, c) + sigmoid_function(r_covi, r_covj, r_ij, 4/3)
        
        else: 
                return np.round(sigmoid_function(r_covi, r_covj, r_ij, c) + sigmoid_function(r_covi, r_covj, r_ij, 4/3))


def loss_function(params):
        

        predicted = bond_order(params)
        
        L = np.sqrt(((predicted- df["nbond"])**2).mean(axis=0))

        print(params, L)

        return L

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

        initial_guess = 4/3

        result = optimize.minimize(loss_function, initial_guess, bounds=[(0, 2)])

        if result.success:
                fitted_params = result.x

                print(fitted_params)
        else:
                raise ValueError(result.message)

        df["predicted"] = bond_order(0.915, integer = False)

        print(round(df["predicted"]).value_counts())

        print(df["nbond"].value_counts())




import os
from molbar.geometrical_object.vector import Vector
import numpy as np

def test_do_nothing():
    pass

def test_distance_vector():

    i = np.array([10,2,1])

    j = np.array([1,3,2])

    d = Vector(i,j).distance_vector()

    np.testing.assert_array_equal(d, np.array([9,-1,-1]), "Distance vector calculation is wrong.")

def test_unit_vector():

    i = np.array([10,2,1])
    
    j = np.array([1,3,2])

    u = Vector(i,j).unit_vector()

    np.testing.assert_array_equal(u, np.array([9,-1,-1])/np.sqrt(83), "Distance vector calculation is wrong.")

def test_calculate_distance():

    i = np.array([12,2,1])
    
    j = np.array([13,9,2])

    u = Vector(i,j).calculate_distance()

    assert u == np.sqrt(51), "Distance calculation is wrong."

def test_calculate_angle():

    i = np.array([1,0,0])
    
    j = np.array([0,0,0])

    k = np.array([0,1,0])

    alpha = Vector(i,j,k).calculate_angle()

    assert alpha == 90, "Angle calculation is wrong."

def test_calculate_dihedral():

    i = np.array([1,0,0])
    
    j = np.array([0,0,0])

    k = np.array([0,1,0])

    l = np.array([-1,1,0])

    alpha = Vector(i,j,k,l).calculate_dihedral()

    assert alpha == 180, "Dihedral calculation is wrong."

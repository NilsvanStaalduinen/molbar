import os
import numpy as np
from setuptools import setup, find_packages
from numpy.distutils.core import setup, Extension

fortran_helper = Extension(name='molbar.force_field.fortran_helper', sources=[
    'molbar/force_field/fortran_helper.f90'])
#numpyf90 = Extension(name='molbar.force_field.numpy', sources=[
#    'molbar/force_field/numpy.f90'])

numerical = Extension(name='molbar.idealization.numerical_derivatives', sources=[
    'molbar/idealization/fortran_numerical_derivatives.f90'])

inv_rij_derivatives = Extension(name='molbar.force_field.inv_rij_derivatives',
                                sources=[
                                    'molbar/force_field/inv_rij_derivatives.f90'],
                                depends=['molbar/force_field/fortran_helper.so'])

a_angle_derivatives = Extension(name='molbar.force_field.a_angle_derivatives',
                                sources=[
                                    'molbar/force_field/a_angle_derivatives.f90'],
                                depends=['molbar/force_field/fortran_helper.so'])


b_angle_derivatives = Extension(name='molbar.force_field.b_angle_derivatives',
                                sources=[
                                    'molbar/force_field/b_angle_derivatives.f90'],
                                depends=['molbar/force_field/fortran_helper.so'])

c_angle_derivatives = Extension(name='molbar.force_field.c_angle_derivatives',
                                sources=[
                                    'molbar/force_field/c_angle_derivatives.f90'],
                                depends=['molbar/force_field/fortran_helper.so',
                                         'molbar/force_field/b_angle_derivatives.so'])

a_dihedral_derivatives = Extension(name='molbar.force_field.a_dihedral_derivatives',
                                   sources=[
                                       'molbar/force_field/a_dihedral_derivatives.f90'],
                                   depends=['molbar/force_field/fortran_helper.so'])


b_dihedral_derivatives = Extension(name='molbar.force_field.b_dihedral_derivatives',
                                   sources=[
                                       'molbar/force_field/b_dihedral_derivatives.f90'],
                                   depends=['molbar/force_field/fortran_helper.so'])

c_dihedral_derivatives = Extension(name='molbar.force_field.c_dihedral_derivatives',
                                   sources=[
                                       'molbar/force_field/c_dihedral_derivatives.f90'],
                                   depends=['molbar/force_field/fortran_helper.so',
                                            'molbar/force_field/b_dihedral_derivatives.so'])

d_dihedral_derivatives = Extension(name='molbar.force_field.d_dihedral_derivatives',
                                   sources=[
                                       'molbar/force_field/d_dihedral_derivatives.f90'],
                                   depends=['molbar/force_field/fortran_helper.so'])

repulsion_derivatives = Extension(name='molbar.force_field.repulsion_derivatives',
                                sources=[
                                    'molbar/force_field/repulsion_derivatives.f90'],
                                depends=['molbar/force_field/fortran_helper.so'])

bond_derivatives = Extension(name='molbar.force_field.bond_derivatives',
                             sources=['molbar/force_field/bond_derivatives.f90'])

angle_derivatives = Extension(name='molbar.force_field.angle_derivatives',
                              sources=[
                                  'molbar/force_field/angle_derivatives.f90'],
                              depends=['molbar/force_field/fortran_helper.so',
                                       'molbar/force_field/a_angle_derivatives.so',
                                       'molbar/force_field/b_angle_derivatives.so',
                                       'molbar/force_field/c_angle_derivatives.so'])

dihedral_derivatives = Extension(name='molbar.force_field.dihedral_derivatives',
                                 sources=[
                                     'molbar/force_field/dihedral_derivatives.f90'],
                                 depends=['molbar/force_field/fortran_helper.so',
                                          'molbar/force_field/a_dihedral_derivatives.so',
                                          'molbar/force_field/b_dihedral_derivatives.so',
                                          'molbar/force_field/c_dihedral_derivatives.so',
                                          'molbar/force_field/d_dihedral_derivatives.so'])
"""
derivatives = Extension(name='molbar.force_field.analytical_derivatives',
                        sources=['molbar/force_field/analytical_derivatives.f90'],
                        depends=['molbar/force_field/repulsion_derivatives.so',
                                 'molbar/force_field/angle_derivatives.so',
                                 'molbar/force_field/bond_derivatives.so',
                                 'molbar/force_field/dihedral_derivatives.so'])
"""
ff_energy = Extension(name='molbar.force_field.energy',
                      sources=['molbar/force_field/energy.f90','molbar/force_field/fortran_helper.f90'],
                      depends=['molbar/force_field/fortran_helper.so'])

derivatives = Extension(name='molbar.force_field.analytical_derivatives',
                        sources=['molbar/force_field/analytical_derivatives.f90',
                                 'molbar/force_field/energy.f90',
                                 'molbar/force_field/bond_derivatives.f90',
                                 'molbar/force_field/fortran_helper.f90',
                                 'molbar/force_field/repulsion_derivatives.f90',
                                 'molbar/force_field/dihedral_derivatives.f90',
                                 'molbar/force_field/angle_derivatives.f90',
                                 'molbar/force_field/a_angle_derivatives.f90',
                                 'molbar/force_field/b_angle_derivatives.f90',
                                 'molbar/force_field/c_angle_derivatives.f90',
                                 'molbar/force_field/a_dihedral_derivatives.f90',
                                 'molbar/force_field/b_dihedral_derivatives.f90',
                                 'molbar/force_field/c_dihedral_derivatives.f90',
                                 'molbar/force_field/d_dihedral_derivatives.f90',
                                 'molbar/force_field/inv_rij_derivatives.f90'],
                        depends=['molbar/force_field/fortran_helper.so',
                                 'molbar/force_field/repulsion_derivatives.so',
                                 'molbar/force_field/angle_derivatives.so',
                                 'molbar/force_field/a_angle_derivatives.so',
                                 'molbar/force_field/b_angle_derivatives.so',
                                 'molbar/force_field/c_angle_derivatives.so',
                                 'molbar/force_field/a_dihedral_derivatives.so',
                                 'molbar/force_field/b_dihedral_derivatives.so',
                                 'molbar/force_field/c_dihedral_derivatives.so',
                                 'molbar/force_field/d_dihedral_derivatives.so',
                                 'molbar/force_field/bond_derivatives.so',
                                 'molbar/force_field/dihedral_derivatives.so',
                                 'molbar/force_field/inv_rij_derivatives.so'])


odp = Extension(name='molbar.indices.odp',
                sources=['molbar/indices/odp.f90'])

extensions = [fortran_helper, inv_rij_derivatives, a_angle_derivatives, b_angle_derivatives, c_angle_derivatives, a_dihedral_derivatives, b_dihedral_derivatives,
              c_dihedral_derivatives, d_dihedral_derivatives, repulsion_derivatives, bond_derivatives, angle_derivatives, dihedral_derivatives, derivatives, ff_energy, odp, numerical]

# I want my readme to be part of the setup, so let's read it.
with open('README.md', 'r') as fh:
    long_description = fh.read()

lib_folder = os.path.dirname(os.path.realpath(__file__))
requirement_path = lib_folder + '/requirements.txt'

if os.path.isfile(requirement_path):
    with open(requirement_path) as f:
        install_requirements = list(f.read().splitlines())

setup(

    # this will be my Library name.
    name='molbar',

    # Want to make sure people know who made it.
    author='Nils van Staalduinen',

    # also an email they can use to reach out.
    author_email='van.staalduinen@pc.rwth-aachen.de',

    # I'm in alpha development still, so a compliant version number is a1.
    # read this as MAJOR VERSION 0, MINOR VERSION 1, MAINTENANCE VERSION 0
    version='0.3.6',

    # here is a simple description of the library, this will appear when someone searches for the library on https://pypi.org/search
    description='Molecular Barcode (MolBar): Hückel-inspired spectral representation of chiral and achiral as well as inorganic and organic molecules.',

    # I have a long description but that will just be my README file, note the variable up above where I read the file.
    long_description=long_description,

    # want to make sure that I specify the long description as MARKDOWN.
    long_description_content_type='text/markdown',

    # here is the URL you can find the code, this is just the GitHub URL.
    url='https://git.rwth-aachen.de/bannwarthlab/MolBar',

    # there are some dependencies to use the library, so let's list them out.
    install_requires=install_requirements,

    # some keywords for my library.
    keywords='graph representation, permuation-invariant, molecular barcode',

    # here are the packages I want 'build.'
    packages=find_packages(include=['molbar']),

    ext_modules=extensions,

    # I also have some package data, like photos and JSON files, so I want to include those too.
    include_package_data=True,

    # additional classifiers that give some characteristics about the package.
    classifiers=[

        # I want people to know it's still early stages.
        'Development Status :: 3 - Alpha',

        # My Intended audience is mostly those who understand science.
           'Intended Audience :: chemists',

           # My License is MIT.
           'License :: OSI Approved :: MIT License',

           # I wrote the client in English
           'Natural Language :: English',

           # The client should work on all OS.
           'Operating System :: OS Independent',

           # The client is intendend for PYTHON 3
           'Programming Language :: Python :: 3'
    ],

    # you will need python 3.7 to use this libary.
    python_requires='>=3.6',

    entry_points={
        'console_scripts': [
            'molbar = molbar.calculation:main']
    }

)

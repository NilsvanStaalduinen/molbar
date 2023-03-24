import os
import numpy as np
from setuptools import setup, find_packages
from numpy.distutils.core import setup, Extension

fortran_helper = Extension(name='molbar.force_field.fortran_helper', sources=[
    'molbar/force_field/fortran_helper.f90'])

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

    name='molbar',

    author='Nils van Staalduinen',

    author_email='van.staalduinen@pc.rwth-aachen.de',

    version='0.3.7',

    description='Molecular Barcode (MolBar): Hückel-inspired spectral representation of chiral and achiral as well as inorganic and organic molecules.',

    long_description=long_description,

    long_description_content_type='text/markdown',

    url='https://git.rwth-aachen.de/bannwarthlab/MolBar',

    install_requires=install_requirements,

    keywords='graph representation, permuation-invariant, molecular barcode',

    packages=find_packages(include=['molbar']),

    ext_modules=extensions,

    include_package_data=True,

    classifiers=[

        'Development Status :: 3 - Alpha',

           'Intended Audience :: chemists',

           'License :: OSI Approved :: MIT License',

           'Natural Language :: English',

           'Operating System :: OS Independent',
           'Programming Language :: Python :: 3'
    ],

    python_requires='>=3.6',

    entry_points={
        'console_scripts': [
            'molbar = molbar.calculation:main']
    }

)

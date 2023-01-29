import os
from setuptools import setup, find_packages
from numpy.distutils.core import setup, Extension

derivatives = Extension(name = 'molbar.idealization.fortran_numerical_derivatives', sources = ['molbar/idealization/fortran_numerical_derivatives.f90'])
odp = Extension(name = 'molbar.idealization.indices.odp', sources = ['molbar/idealization/indices/odp.f90'])

# I want my readme to be part of the setup, so let's read it.
with open("README.md", "r") as fh:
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
      version='0.3.4',

      # here is a simple description of the library, this will appear when someone searches for the library on https://pypi.org/search
      description='Molecular Barcode (MolBar): Hückel-inspired spectral representation of chiral and achiral as well as inorganic and organic molecules.',

      # I have a long description but that will just be my README file, note the variable up above where I read the file.
      long_description=long_description,

      # want to make sure that I specify the long description as MARKDOWN.
      long_description_content_type="text/markdown",

      # here is the URL you can find the code, this is just the GitHub URL.
      url='https://git.rwth-aachen.de/bannwarthlab/MolBar',

      #there are some dependencies to use the library, so let's list them out.
      install_requires = install_requirements,

      #extras_require = {
      # 'build': ['ase', 'dscribe', 'networkx', 'numpy', 'scipy', 'tqdm']
      #},

      # some keywords for my library.
      keywords = 'graph representation, permuation-invariant, molecular barcode',

      # here are the packages I want "build."
      packages=find_packages(include = ['molbar']),

      ext_modules = [derivatives, odp],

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
      python_requires=">=3.6, <3.11",

      entry_points={
        'console_scripts': [
            'molbar = molbar.calculation:main' ]
      }

     )
#!/bin/bash

# Print Python version
echo "Using Python version: $(python --version)"

# Define paths and version variables
molbar_path=~/molbar_project/source
molbar_version=1.1.2
dist_path=$molbar_path/dist
base_venv_name="venv_3"
path_to_venv=$molbar_path/build_wheels
homebrew_path=/opt/homebrew/bin

# Create distribution directory if it doesn't exist
mkdir -p $dist_path

#cibuildwheel --output-dir $dist_path --platform linux --archs x86_64

# Deactivate any active virtual environment
deactivate

# Loop through the Python versions 8 through 12
for version in {12..12}
do
    venv_name="${path_to_venv}/${base_venv_name}${version}"
    
    echo "Creating virtual environment: ${venv_name}"
    
    # Remove existing virtual environment if it exists
    if [ -d "${venv_name}" ]; then
        rm -r "${venv_name}"
    else
        echo "Directory ${venv_name} does not exist."
    fi
    
    # Create a new virtual environment
    ${homebrew_path}/python3.${version} -m venv "${venv_name}"
    
    echo "Activating virtual environment: ${venv_name}"
    source "${venv_name}/bin/activate"
    
    echo "Python version in virtual environment: $(python --version)"
    
    echo "Installing necessary packages"
    pip install numpy scikit-build
    
    # Remove previous build artifacts if they exist
    [ -d $molbar_path/_skbuild ] && rm -r $molbar_path/_skbuild || echo "_skbuild directory does not exist."
    [ -d $molbar_path/molbar.egg-info ] && rm -r $molbar_path/molbar.egg-info || echo "molbar.egg-info directory does not exist."
    
    pip uninstall molbar --yes
    
    # Change to the molbar project directory
    cd $molbar_path
    
    #export CC=/opt/homebrew/bin/gcc-11
    #export CXX=/opt/homebrew/bin/g++-11
    #export FC=/opt/homebrew/bin/gfortran-11
    export MACOSX_DEPLOYMENT_TARGET=11.0
    echo "Building wheel"
    python3 setup.py bdist_wheel
    
    export MACOSX_DEPLOYMENT_TARGET=14.0
    
    # Construct wheel file name
    wheelname="molbar-${molbar_version}-cp3${version}-cp3${version}-macosx_11_0_arm64.whl"
    
    echo "Testing wheel: ${wheelname}"
    
    # Install and test the wheel
    pip install $dist_path/$wheelname
    pip install pytest
    pytest .
    
    # Deactivate the virtual environment
    deactivate
    
done

echo "Wheel building and testing completed."
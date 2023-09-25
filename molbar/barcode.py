import os
import sys
import copy
import time
import numpy as np
from tqdm import tqdm
from typing import Union
from joblib import Parallel, delayed
from molbar.molgraph.molgraph import MolGraph
from molbar.topography.unification import unify_fragments
from molbar.barcodes.barcodes import _get_barcode, _get_topology_barcodes
from molbar.helper.debug import _write_debug, _get_debug_path
from molbar.helper.printer import Printer
from molbar.exceptions.error import MolBarGenerationError
from molbar.helper.input import _transform_constraints


def get_molbar(files: list, debug=False, threads=1, save=False, timing=False, input_constraints=None, progress=False,  mode="mb", _commandline=False) -> Union[list, str]:
    """
    Initializes the calculation of the molecular barcode for a list of files.

    Args:

        files (list or str): Either a list of file paths or a file path for which MolBar should be created. 
        debug (bool): Whether debugging information should be printed. Writes a directory named "debug_filename" to the input file directory. Contains optimization trajectories and a .json file with molecular information needed to generate the molecular barcode.
        threads (int): The number of threads to use for the calculation. Only necessary if multiple files are processed at once.
        save (bool): Whether to save the result to a .mb file.
        timing (bool): Whether to print the duration of the calculation.
        input_constraints (list): A list of dictionaries or a single dictionary containing the constraints for the calculation. For a list of files [files1, files2, ....] it must be in the form of [constraint_file1, constraint_file2, ...], 
        A constraint looks like this:
                                        {'bond_order_assignment': True, #Wether to calculate bond orders
                                        'cycle_detection': True, #Wether
                                        'repulsion_charge': 100.0, 
                                        'constraints': {'bonds': [{'atoms': [1,2], value=1.5]},...]
                                                        'angles': [{'atoms': [1,2,3], value=90.0]},...], 
                                                        'dihedrals': [{'atoms': [1,2,3,4], value=180.0},...]
                                                        }
                                        }
        progress (bool): Whether to print a progress bar.
        mode (str): The mode to use for the calculation. Either "mb" (default, calculates MolBar), "topo" (topology part only) or "opt" (using stand-aloneforce field idealization, writes ".log" with trajectory and ".opt" with final structure).

    Returns:
        list or str: A list containing the path to the input file and the molecular barcode as a string or only the molecular barcode if only one file was processed.
    """

    # if files is a single file, run single calculation.
    if isinstance(files, str):

        if input_constraints:

            # Checks if constraints is a dictionary.
            if isinstance(input_constraints, dict) == False:

                raise TypeError(
                    "Constraints parameter must be a single dictionary containing the constraints for the calculation. Check documentation for more information.")

        result = _run_calc(file=files, single_constraint=copy.deepcopy(
            input_constraints), debug=debug, save=save, timing=timing, mode="mb", commandline=_commandline)

        if save == False:

            return result[1]

    else:

        # If no constraints are provided for a list of files, set constraints to a list of empty dictionaries.
        if not input_constraints:

            input_constraints = [{}]*len(files)

        # Checks if constraints is a list.

        if isinstance(input_constraints, list) == False:

            raise TypeError(
                "Constraints parameter must be a list of dictionaries containing the constraints for the calculation. Check documentation for more information.")

        if len(files) != len(input_constraints):

            raise ValueError("Number of files and constraints do not match.")

        # If progress is True, use tqdm to print a progress bar.
        if progress:

            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug, save=save, timing=timing,
                                                                  mode=mode, commandline=_commandline) for single_constraint, file in tqdm(zip(input_constraints, files), total=len(files), file=sys.stdout))

        else:
            results = Parallel(n_jobs=threads)(delayed(_run_calc)(file=file, single_constraint=copy.deepcopy(single_constraint), debug=debug,
                                                                  save=save, timing=timing, mode=mode, commandline=_commandline) for single_constraint, file in zip(input_constraints, files))

    # only return the molecular barcode if we're in command line mode.
    if (_commandline == False) & (save == False):

        return results


def _run_calc(file="coord.xyz", single_constraint={}, debug=False, save=False, timing=False, mode="mb", commandline=False):
    """
    Initializes the calculation of the molecular barcode for a single file with a single constraint.

    Args:
        file (str): The path to the input file to be processed.
        single_constraint (dict): A dictionary containing the constraint for the calculation.
        debug (bool): Whether to print debugging information.
        save (bool): Whether to save the result to a file.
        timing (bool): Whether to print the duration of the calculation.
        mode (str): The mode to use for the calculation.
        commandline (bool): Whether to print the result to the command line.

    Returns:
        If `commandline` is True, returns None. Otherwise, returns a list with two items:
        the path to the input file, and the molecular barcode as a string.
    """

    # Transform the constraints to the format used by MolGraph.
    transformed_constraint = _transform_constraints(file, single_constraint)

    if mode != "opt":

        # If we're not in optimization mode, calculate the molecular barcode using the Identifier class.

        start = time.time()

        try:

            if mode == "mb":

                mb = _get_molbar(file, transformed_constraint, debug)

            elif mode == "topo":

                mb = _get_topobar(file, transformed_constraint, debug)

        except:

            raise MolBarGenerationError(file)

        end = time.time()

        if timing:
            # Print the duration of the calculation if `timing` is True.
            print("Duration [s]: " +
                  str(np.round(end-start, 3)), file=sys.stderr)

        if save:
            # If `save` is True, save the result to a file.
            output = file.replace(".xyz", ".mb").replace(
                ".coord", ".mb").replace(".sdf", ".mb").replace(".mol", ".mb")
            with open(output, 'w') as output_file:
                print(mb, file=output_file)

        elif (commandline) & (not save):
            # If we're in command line mode and `save` is False, print the result to the command line.
            print(mb, file=sys.stdout)

        elif (not commandline):
            # If we're not in command line mode, return the result as a list.
            _, fname = os.path.split(file)
            return [fname, mb]

        else:
            pass

    else:
        # If we're in optimization mode, run FullOpt and return None.

        start = time.time()

        try:

            _optimize(file, transformed_constraint, debug)

        except:

            raise MolBarGenerationError(file)

        end = time.time()

        if timing:
            # Print the duration of the calculation if `timing` is True.
            print("Duration [s]: " +
                  str(np.round(end-start, 3)), file=sys.stderr)


def _get_molbar(file: str, single_constraint: dict, debug: bool, multiple=False) -> Union[list, str]:
    """
    Sets up the MolGraph object for thecalculation of the molecular barcode for a single file with a single constraint.
    Args:
        file (str): The path to the input file to be processed.
        single_constraint (dict): A dictionary containing the constraint for the calculation. See documentation for more information.
        debug (bool): Whether to print debugging information.
        multiple (bool, optional): If filename should be returned. Needed for several files processed at once. Defaults to False.

    Returns:
        Union[list, str]: Either list with filename and molecular barcode or only molecular barcode.
    """

    # Initialize MolGraph object.
    molgraph = MolGraph()

    # Set the constraint for the calculation.
    molgraph.constraints = single_constraint

    # Read the input file.
    molgraph.from_file(filepath=file)

    molgraph.set_nodes_visible(include_all=True)

    molgraph.define_edges()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Calculate bond orders if allowed by constraints.
    if molgraph.constraints.get("bond_order_assignment") != False:

        start = time.time()

        molgraph.assign_bond_orders()

        end = time.time()

        molgraph.bo_time = np.round(end-start, 6)

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Calculate the atomic priorities.
    start = time.time()

    molgraph.calculate_priorities()

    end = time.time()

    molgraph.prio_time = np.round(end-start, 6)

    # Detects cycles if allowed by constraints.
    if molgraph.constraints.get("cycle_detection") != False:

        start = time.time()

        molgraph.detect_cycles()

        end = time.time()

        molgraph.cycle_time = np.round(end-start, 6)

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    #Define bond constrains

    molgraph.constrain_bond_lengths()

    # Calculate the VSEPR geometry of each nodes.
    molgraph.classify_nodes_geometry(is_adjacent_visible=True)

    # Define angle constraints and internal dihedral constraints based on VSEPR geometry.
    molgraph.constrain_nodes_angles(is_adjacent_visible=True)

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Define dihedral constraints based on double bonds.
    molgraph._add_db_dihedral_constraints()

    # Define dihedral constraints based on cycles.
    molgraph._add_cycle_dihedral_constraints()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Fragmentation of the molecule based on rigidity analysis.
    molgraph.rigid_fragmentation(include_all=True)

    molgraph.set_nodes_visible(include_all=True)

    # Get debug path based on file path.
    debug_path = _get_debug_path(file)

    # Unification of fragemnts based on force field.
    start = time.time()

    molgraph = unify_fragments(
        molgraph, write_trj=debug, debug_path=debug_path)
    
    end = time.time()

    molgraph.ff_time = np.round(end-start, 6)

    molbar_str = _get_barcode(molgraph)

    if debug:

        _write_debug(molbar_str, molgraph, debug_path)

    if multiple:

        return file, molbar_str

    else:

        return molbar_str


def _get_topobar(file: str, single_constraint: dict, debug: bool, multiple=False) -> Union[list, str]:
    """
    Sets up the MolGraph object for the calculation of the topology part of the molecular barcode for a single file with a single constraint.
    Args:
        file (str): The path to the input file to be processed.
        single_constraint (dict): A dictionary containing the constraint for the calculation. See documentation for more information.
        debug (bool): Whether to print debugging information.
        multiple (bool, optional): If filename should be returned. Needed for several files processed at once. Defaults to False.

    Returns:
        Union[list, str]: Either list with filename and molecular barcode or only molecular barcode.
    """

    # Initialize MolGraph object.
    molgraph = MolGraph()

    # Set the constraint for the calculation.
    molgraph.constraints = single_constraint

    # Read the input file.
    molgraph.from_file(filepath=file)

    # Define edges from coordinates of input file.
    molgraph.define_edges()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    topobar_str = _get_topology_barcodes(molgraph)

    # Get debug path based on file path.
    debug_path = _get_debug_path(file)

    if debug:

        _write_debug(topobar_str, molgraph, debug_path)

    if multiple:

        return file, topobar_str

    else:

        return topobar_str


def _optimize(file: str, single_constraint: dict, debug: bool, multiple=False) -> Union[list, str]:
    """
    Sets up the MolGraph object to idealize a whole molecule with the force field.
    Args:
        file (str): The path to the input file to be processed.
        single_constraint (dict): A dictionary containing the constraint for the calculation. See documentation for more information.
        debug (bool): Whether to print debugging information.
        multiple (bool, optional): If filename should be returned. Needed for several files processed at once. Defaults to False.

    Returns:
        Union[list, str]: Either list with filename and molecular barcode or only molecular barcode.
    """

    # Initialize MolGraph object.
    molgraph = MolGraph()

    # Set the constraint for the calculation.
    molgraph.constraints = single_constraint

    # Read the input file.
    molgraph.from_file(filepath=file)

    # Define edges from coordinates of input file.
    molgraph.define_edges()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Calculate bond orders if allowed by constraints.
    if molgraph.constraints.get("bond_order_assignment") != False:

        molgraph.assign_bond_orders()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Calculate the atomic priorities.
    molgraph.calculate_priorities()

    # Detects cycles if allowed by constraints.
    if molgraph.constraints.get("cycle_detection") != False:

        molgraph.detect_cycles()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Calculate the VSEPR geometry of each nodes.
    molgraph.classify_nodes_geometry(is_adjacent_visible=True)

    # Define angle constraints and internal dihedral constraints based on VSEPR geometry.
    molgraph.constrain_nodes_angles(is_adjacent_visible=True)

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # Define dihedral constraints based on double bonds.
    molgraph._add_db_dihedral_constraints()

    # Define dihedral constraints based on cycles.
    molgraph._add_cycle_dihedral_constraints()

    # Set all nodes to visible.
    molgraph.set_nodes_visible(include_all=True)

    # All atoms are one fragment
    molgraph.add_node_data(attribute="fragment_id", new_data=[
        0]*molgraph.return_n_atoms())

    molgraph.set_nodes_visible(include_all=True)

    molgraph.set_edges_visible(include_all=True)

    # Get debug path based on file path.
    debug_path = _get_debug_path(file)

    # Unification of fragemnts based on force field.
    molgraph = unify_fragments(
        molgraph, write_trj=debug, debug_path=debug_path)

    n_atoms = molgraph.return_n_atoms()

    final_energy = molgraph.fragments_data[0]["final_energy"]

    final_geometry = molgraph.fragments_data[0]["final_geometry"]

    elements = molgraph.fragments_data[0]["elements"]

    root, _ = os.path.splitext(file)

    Printer(n_atoms, final_energy, final_geometry,
            elements, root + ".opt").print()

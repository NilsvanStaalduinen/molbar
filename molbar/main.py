"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import sys
import os
import json
from typing import Dict, List, Any
from molbar.utils.debug import _get_debug_path, _mkdir_debug_path
from molbar.utils.parser import MolParser
from molbar.barcode import get_molbar_from_file, get_molbars_from_files

class MolbarError(Exception):
    """Custom exception for Molbar-related errors."""
    pass


class FileProcessingError(MolbarError):
    """Exception raised when file processing fails."""
    pass

def main() -> None:
    """
    Main function for molbar. Parses arguments and calls the appropriate functions.
    
    This function handles command-line argument parsing and orchestrates the molecular
    barcode calculation process. It supports various options including:
    - Total molecular charge specification
    - Spin multiplicity configuration
    - Steric and electronic hindrance thresholds
    - Debug and timing modes
    - Parallel processing for multiple files
    
    Raises:
        MolbarError: If argument parsing or barcode calculation fails.
    """
    try:
        # Parse arguments first
        arguments = MolParser().return_arguments()        
        _validate_arguments(arguments)
        _init_barcode_calculation(arguments)
    except KeyboardInterrupt:
        sys.exit(1)



def _validate_arguments(arguments: Dict[str, Any]) -> None:
    """
    Validates the parsed arguments.
    
    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
            Expected keys include: files, threads, mode, charge, multiplicity, 
            steric_thrs, electronic_thrs, and various options.
        
    Raises:
        ValueError: If arguments are invalid.
    """
    if not arguments.get("files"):
        raise ValueError("No input files provided")
    
    for file_path in arguments["files"]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Input file not found: {file_path}")
        if not os.path.isfile(file_path):
            raise ValueError(f"Path is not a file: {file_path}")
    
    # Validate threads parameter
    if arguments.get("threads", 1) < 1:
        raise ValueError("Number of threads must be at least 1")
    
    # Validate mode parameter
    valid_modes = {"mb", "topo", "opt"}
    if arguments.get("mode", "mb") not in valid_modes:
        raise ValueError(f"Invalid mode. Must be one of: {valid_modes}")


def _init_barcode_calculation(arguments: Dict[str, Any]) -> None:
    """
    Initializes the calculation of the molecular barcode.

    Routes to single-file or multi-file processing based on the number of input files.
    Passes all configuration parameters including charge, multiplicity, and threshold settings.

    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
            Includes molecular properties (charge, multiplicity), calculation settings
            (steric_thrs, electronic_thrs, mode), and output options (save, data, progress).
        
    Raises:
        FileProcessingError: If file processing fails.
    """
    if len(arguments["files"]) == 1:
        _process_single_file(arguments)
    else:
        _process_multiple_files(arguments)



def _process_single_file(arguments: Dict[str, Any]) -> None:
    """
    Processes a single molecular file to calculate the molecular barcode.

    Uses the specified molecular properties (charge, multiplicity) and calculation
    settings (steric_thrs, electronic_thrs) to generate the barcode. Optionally
    saves debug information and trajectory data.

    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
            Required keys: files, charge, multiplicity, steric_thrs, electronic_thrs,
            mode, data, time, constraints, debug, log_file, no_console.
        
    Raises:
        FileProcessingError: If file processing fails.
    """
    file_path = arguments["files"][0]
    if arguments["data"]:
        result = get_molbar_from_file(
            file_path,
            total_charge=arguments["charge"],
            multiplicity=arguments["multiplicity"],
            steric_thrs=arguments["steric_thrs"],
            electronic_thrs=arguments["electronic_thrs"],
            return_data=arguments["data"],
            timing=arguments["time"],
            input_constraint=arguments["constraints"][0],
            mode=arguments["mode"],
            write_trj=arguments["data"],
            debug=arguments["debug"],
            log_file=arguments["log_file"],
            no_console=arguments["no_console"]

        )
        barcode = result[0]
        _save_debug_info(file_path, result[1])
    else:
        barcode = get_molbar_from_file(
            file_path,
            total_charge=arguments["charge"],
            multiplicity=arguments["multiplicity"],
            steric_thrs=arguments["steric_thrs"],
            electronic_thrs=arguments["electronic_thrs"],
            return_data=arguments["data"],
            timing=arguments["time"],
            input_constraint=arguments["constraints"][0],
            mode=arguments["mode"],
            debug=arguments["debug"],
            log_file=arguments["log_file"],
            no_console=arguments["no_console"]
        )

    _save_or_print_barcode(arguments, barcode)
        


def _process_multiple_files(arguments: Dict[str, Any]) -> None:
    """
    Processes multiple molecular files to calculate the molecular barcodes.

    Processes files in parallel using the specified number of threads. Applies
    the same molecular properties (charge, multiplicity) and calculation settings
    (steric_thrs, electronic_thrs) to all files, or uses per-file values if provided.

    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
            Required keys: files, charge, multiplicity, steric_thrs, electronic_thrs,
            threads, mode, data, time, constraints, progress, debug, log_file, no_console.
        
    Raises:
        FileProcessingError: If file processing fails.
    """
    files = arguments["files"]
    
    if arguments["data"]:
        results = get_molbars_from_files(
            files,
            total_charges=arguments["charge"],
            multiplicities=arguments["multiplicity"],
            steric_thrs=arguments["steric_thrs"],
            electronic_thrs=arguments["electronic_thrs"],
            return_data=arguments["data"],
            threads=arguments["threads"],
            timing=arguments["time"],
            input_constraints=arguments["constraints"],
            progress=arguments["progress"],
            mode=arguments["mode"],
            write_trj=arguments["data"],
            debug=arguments["debug"],
            log_file=arguments["log_file"],
            no_console=arguments["no_console"]
        )
        barcodes = [result[0] for result in results]
        for filename, result in zip(files, results):
            _save_debug_info(filename, result[1])
    else:
        barcodes = get_molbars_from_files(
            files,
            total_charges=arguments["charge"],
            multiplicities=arguments["multiplicity"],
            steric_thrs=arguments["steric_thrs"],
            electronic_thrs=arguments["electronic_thrs"],
            return_data=arguments["data"],
            threads=arguments["threads"],
            timing=arguments["time"],
            input_constraints=arguments["constraints"],
            progress=arguments["progress"],
            mode=arguments["mode"],
            write_trj=arguments["data"],
            debug=arguments["debug"],
            log_file=arguments["log_file"],
            no_console=arguments["no_console"]
        )

    _save_or_print_barcodes(arguments, barcodes)
        



def _save_debug_info(filename: str, data: Dict[str, Any]) -> None:
    """
    Saves debug information to a JSON file.

    Args:
        filename: The name of the molecular file.
        data: The debug data to save.
        
    Raises:
        OSError: If directory creation or file writing fails.
    """
    try:
        debug_path = _get_debug_path(filename)
        if not os.path.isdir(debug_path):
            _mkdir_debug_path(debug_path)
        
        output_file = os.path.join(debug_path, "output.json")
        with open(output_file, "w", encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except (OSError, IOError) as e:
        raise


def _save_or_print_barcode(arguments: Dict[str, Any], barcode: str) -> None:
    """
    Saves or prints the molecular barcode.

    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
        barcode: The molecular barcode to save or print.
        
    Raises:
        OSError: If file writing fails.
    """
    if not barcode:
        return
    
    try:
        if arguments["save"]:
            file_without_extension = os.path.splitext(arguments["files"][0])[0]
            output_path = file_without_extension + ".mb"
            with open(output_path, "w", encoding='utf-8') as output_file:
                output_file.write(barcode + '\n')
        else:
            print(barcode, file=sys.stdout)
    except (OSError, IOError) as e:
        raise


def _save_or_print_barcodes(arguments: Dict[str, Any], barcodes: List[str]) -> None:
    """
    Saves or prints multiple molecular barcodes.

    Args:
        arguments: A dictionary containing the parsed arguments from the command line.
        barcodes: A list of molecular barcodes to save or print.
        
    Raises:
        OSError: If file writing fails.
        ValueError: If the number of barcodes doesn't match the number of files.
    """
    if len(barcodes) != len(arguments["files"]):
        raise ValueError(f"Number of barcodes ({len(barcodes)}) doesn't match number of files ({len(arguments['files'])})")
    
    try:
        if arguments["save"]:
            for filename, barcode in zip(arguments["files"], barcodes):
                if not barcode:
                    continue
                    
                file_without_extension = os.path.splitext(filename)[0]
                output_path = file_without_extension + ".mb"
                with open(output_path, "w", encoding='utf-8') as output_file:
                    output_file.write(barcode + '\n')
        else:
            for barcode in barcodes:
                if barcode:
                    print(barcode, file=sys.stdout)
    except (OSError, IOError) as e:
        raise MolbarError(f"Failed to save or print barcodes: {e}") from e

if __name__ == "__main__":
    main()
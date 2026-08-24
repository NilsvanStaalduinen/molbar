"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

from argparse import ArgumentParser

from molbar.utils.input import (
    DEFAULT_WBO_CONNECTIVITY_THRS,
    DEFAULT_WBO_ELECTRONIC_THRS,
    load_xtb_wbo_file,
)

class MolParser(ArgumentParser):
    """
    ArgumentParser-derived objects to collect the arguments given by the commandline.

    Methods:
        return_arguments -> dict: Returns a dict of all given arguments, containing following keys:

                files: list, paths to .xyz-files.
                debug: bool, if debug file should be generated.
                threads: int, number of threads (if several .xyz should be handled in parallel
                omb: bool, if MolBar should be stored in .mb-file
                time: bool, if timings should be printed out.
                progress: bool, use a progress bar to illustrate the progress.
    """

    def __init__(self) -> None:
        """
        Constructs MolParser object.

        Args:
            None
        """

        super().__init__()

        self.add_argument("files", type=str, nargs="+", help="file(s)")

        self.add_argument(
            "-i",
            "--inp",
            type=str,
            nargs="+",
            help="Path to input file to add further constraints. Example input can be found in the documentation.",
        )

        self.add_argument(
            "-w",
            "--wbo",
            type=str,
            nargs="+",
            help="Path to a plain Wiberg bond order file as written by an xtb single point, "
                 "one per input file. Bonds are taken from this file instead of being "
                 "perceived from the geometry. Alternative to supplying 'custom_wbo' via -i.",
        )

        self.add_argument(
            "--wbo-thrs",
            type=float,
            default=DEFAULT_WBO_CONNECTIVITY_THRS,
            help=f"Minimum Wiberg bond order for two atoms to count as bonded when reading "
                 f"a --wbo file (default: {DEFAULT_WBO_CONNECTIVITY_THRS}).",
        )

        self.add_argument(
            "--wbo-electronic-thrs",
            type=float,
            default=DEFAULT_WBO_ELECTRONIC_THRS,
            help=f"Minimum Wiberg bond order for a bond to count as electronically hindered "
                 f"when reading a --wbo file (default: {DEFAULT_WBO_ELECTRONIC_THRS}).",
        )

        self.add_argument(
            "-d",
            "--data",
            action="store_true",
            default=False,
            help='Whether to write MolBar data. Writes a "filename/" directory containing a json file with important information that defines MolBar. Writes idealization trajectories of each fragment to same directory. ',
        )

        self.add_argument(
            "-T",
            "--threads",
            type=int,
            default=1,
            help="The number of threads to use for parallel processing of several files. MolBar generation for a single file is not parallelized. Usage as molbar *.xyz -T 8 -s",
        )

        self.add_argument(
            "-s",
            "--save",
            action="store_true",
            default=False,
            help='Whether to save the result to a file of type "filename.mb"',
        )

        self.add_argument(
            "-t",
            "--time",
            action="store_true",
            default=False,
            help="Print out timings.",
        )

        self.add_argument(
            "-p",
            "--progress",
            action="store_true",
            default=False,
            help="Use a progress bar to illustrate the progress.",
        )

        self.add_argument(
            "-c",
            "--charge",
            type=int,
            default=0,
            help="The total charge of the molecule(s).",
        )

        self.add_argument(
            "-M",
            "--multiplicity",
            type=int,
            default=1,
            help="The multiplicity of the molecule(s).",
        )

        self.add_argument(
            "-S",
            "--steric-thrs",
            type=float,
            default=0.75,
            help="The steric hindrance threshold (equals probability) for bond classification. For a lower threshold, more bonds will be classified as sterically hindered.",
        )
        self.add_argument(
            "-E",
            "--electronic-thrs",
            type=float,
            default=0.66,
            help="The electronic hindrance threshold (equals probability) for bond classification. For a lower threshold, more bonds will be classified as electronically hindered.",
        )

        self.add_argument(
            "-m",
            "--mode",
            type=str,
            choices=["mb", "topo"],
            default="mb",
            help='The mode to use for the calculations (either "mb" (default, calculates MolBar), "topo" (topology part only))',
        )
        self.add_argument(
            "--debug",
            action="store_true",
            default=False,
            help='Enable verbose output (DEBUG level logging).'
        )

        self.add_argument(
            "--log-file",
            type=str,
            help='Specify a custom log file path.'
        )

        self.add_argument(
            "--no-console",
            action="store_true",
            default=False,
            help='Disable console logging (file logging only).'
        )

        self.arguments = self.parse_args()

    def return_arguments(self) -> dict:
        """
        return_arguments -> dict: Returns a dict of all given arguments, containing following keys:

                files: list, paths to .xyz-files.
                debug: bool, if debug file should be generated.
                threads: int, number of threads (if several .xyz should be handled in parallel)
                omb: bool, if MolBar should be stored in .mb-file.
                time: bool, if timings should be printed out.
        """

        if self.arguments.inp and self.arguments.wbo:

            raise ValueError(
                "-i/--inp and -w/--wbo both define the bonding and cannot be combined. "
                "Use --wbo for an xtb wbo file, or put 'custom_wbo' in the -i input file."
            )

        if self.arguments.wbo:

            if len(self.arguments.files) != len(self.arguments.wbo):

                raise ValueError(
                    f"Number of files ({len(self.arguments.files)}) and wbo files "
                    f"({len(self.arguments.wbo)}) do not match."
                )

            constraints = [
                load_xtb_wbo_file(
                    wbo_file,
                    connectivity_thrs=self.arguments.wbo_thrs,
                    electronic_thrs=self.arguments.wbo_electronic_thrs,
                )
                for wbo_file in self.arguments.wbo
            ]

        elif self.arguments.inp:

            if len(self.arguments.files) != len(self.arguments.inp):

                raise ValueError("Number of files and control files do not match.")

            constraints = self.arguments.inp

        else:

            empty_constraints = None

            constraints = [empty_constraints] * len(self.arguments.files)

        return {
            "files": self.arguments.files,
            "charge": self.arguments.charge,
            "multiplicity": self.arguments.multiplicity,
            "steric_thrs": self.arguments.steric_thrs,
            "electronic_thrs": self.arguments.electronic_thrs,
            "data": self.arguments.data,
            "threads": self.arguments.threads,
            "save": self.arguments.save,
            "time": self.arguments.time,
            "constraints": constraints,
            "progress": self.arguments.progress,
            "mode": self.arguments.mode,
            "debug": self.arguments.debug,
            "log_file": self.arguments.log_file,
            "no_console": self.arguments.no_console,
        }

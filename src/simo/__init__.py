"""Package for simulating sequence evolution."""
import logging

from simo.config import SimulationConfig as SimulationConfig
from simo.evolve import SequenceEvolver as SequenceEvolver
from simo.simulator import Simulator as Simulator
from simo.simulation_runner import SimulationRunner as SimulationRunner
from simo.simulation_runner import run_simulations_to_file as run_simulations_to_file

__version__ = "0.1.0"

# Prevent "No handler found" warnings when SIMO is used as a library
# without explicit logging configuration. Applications configure their
# own handlers; this NullHandler ensures SIMO stays silent by default.
logging.getLogger(__name__).addHandler(logging.NullHandler())
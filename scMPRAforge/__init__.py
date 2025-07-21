
#just expose everything to the API.
#minimal overhead for faster dev speed
#change later to expose individual functions explicitly

#need to also import core and util dependencies here
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logging
import umi_tools
import patsy
import statsmodels.discrete.count_model as smdc
from tensorzinb.tensorzinb import TensorZINB
from formulaic import Formula
from enum import Enum
from dask.distributed import Client

# Create a logger
logger = logging.getLogger("scMPRAforge")
logger.setLevel(logging.INFO)  # Default to showing INFO and above

# Create a console handler that prints messages to stdout
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Define a simple formatter
formatter = logging.Formatter("%(name)s: %(levelname)s: %(message)s")
console_handler.setFormatter(formatter)

# Add the handler to the logger
logger.addHandler(console_handler)


from .core import *  # Imports everything public from core.py
from .utils import *  # Imports everything public from utils.py

__all__ = [name for name in dir() if not name.startswith("_")]  # Expose all non-private functions

#over-ride for a function I want to expose for testing
from .core import _tensorzinb_fit
__all__.append("_tensorzinb_fit")

__version__ = "-1"

#Delete symbols used internally
del pd, sns, plt, logging, umi_tools, patsy, smdc, TensorZINB, Formula, Enum, Client



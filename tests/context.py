import os
import sys

# Use the dazzle package in this repository if the scripts are run from it; otherwise fall back to
# an installed copy (pip install -e .).
_repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if os.path.isfile(os.path.join(_repo, 'dazzle', '__init__.py')):
    sys.path.insert(0, _repo)

from dazzle import dazzle
from dazzle import utils
from dazzle import photometry
from dazzle import detect
from dazzle import image_io
from dazzle import epsf
from dazzle import variability

import os
import json
import numpy as np
from astropy.io import fits


def find_config(name: str, script_file: str) -> str:
    """
    Locate a configuration file given on the command line: as given (absolute, or relative to the
    current directory), or else relative to the directory of the script (the original convention).
    """
    if os.path.isfile(name):
        return os.path.abspath(name)
    beside_script = os.path.join(os.path.dirname(os.path.abspath(script_file)), name)
    if os.path.isfile(beside_script):
        return beside_script
    raise FileNotFoundError(f"Configuration file {name} not found in the current directory ({os.getcwd()}) "
                            f"or beside the script ({os.path.dirname(os.path.abspath(script_file))}).")


def read_config(config_file: str) -> dict:
    """
    Read a JSON configuration file.

    Required: "output_dir", "input_xrange", "input_yrange", and the input images, given either as
      "image_list"             a text file listing the images (see read_image_list), or
      "data_dir", "data_root"  every .fits or .asdf file in data_dir whose name contains data_root, sorted by name.
    If both are given, "image_list" is used.

    A relative "image_list" path is taken relative to the directory of the configuration file, and is
    stored back in the returned dictionary as an absolute path.
    """

    with open(config_file) as file:
        config_data = json.load(file)

    for field in ["output_dir", "input_xrange", "input_yrange"]:
        if field not in config_data:
            raise ValueError(f"Missing field {field} in {config_file}.")

    if "image_list" in config_data:
        image_list = os.path.expanduser(config_data["image_list"])
        if not os.path.isabs(image_list):
            image_list = os.path.join(os.path.dirname(os.path.abspath(config_file)), image_list)
        config_data["image_list"] = image_list
    elif not ("data_dir" in config_data and "data_root" in config_data):
        raise ValueError(f"{config_file} must give either \"image_list\" or both \"data_dir\" and \"data_root\".")

    os.makedirs(config_data["output_dir"], exist_ok=True)

    return config_data


def read_image_list(list_file: str, data_dir: str = None) -> list[str]:
    """
    Read a list of input image files, one per line, and return their paths in the order listed.

    - Blank lines, and everything from a "#" to the end of a line, are ignored.
    - Only the first whitespace-separated item on a line is used, so the file may carry extra
      columns (e.g. observation time). File names containing spaces are therefore not supported.
    - Relative paths are taken relative to data_dir if it is given, otherwise relative to the
      directory containing the list file.

    The order matters: the first image is the astrometric reference, and the detection stage treats
    the images as a time series in this order.
    """

    base = data_dir if data_dir is not None else os.path.dirname(os.path.abspath(list_file))

    files = []
    with open(list_file) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            name = os.path.expanduser(line.split()[0])
            files.append(name if os.path.isabs(name) else os.path.join(base, name))

    if len(files) == 0:
        raise ValueError(f"No images listed in {list_file}.")

    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        shown = "\n  ".join(missing[:10]) + ("\n  ..." if len(missing) > 10 else "")
        raise FileNotFoundError(f"{len(missing)} of the {len(files)} images listed in {list_file} were not found:\n  {shown}")

    # Output files are named after the input file name, so names must be unique even across directories
    # (and across extensions: x.asdf and x.fits would both give d_05_x.fits)
    names = [output_name(f) for f in files]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"File names listed more than once in {list_file} (output files are named after "
                         f"them, so they must be unique): {duplicates[:10]}")

    return files


def input_image_files(config_data: dict) -> list[str]:
    """The input images for a configuration read by read_config: from "image_list" if given,
    otherwise every .fits or .asdf file in "data_dir" whose name contains "data_root", sorted by name."""

    if "image_list" in config_data:
        return read_image_list(config_data["image_list"], config_data.get("data_dir"))

    from .image_io import is_input_image
    files = [f"{config_data['data_dir']}/{f}" for f in os.listdir(config_data["data_dir"]) if
             config_data["data_root"] in f and is_input_image(f)]
    files.sort()
    return files


def output_name(input_file: str) -> str:
    """Base name used for files written from an input image: its name with the extension (.asdf, .fits)
    replaced by .fits."""
    name = os.path.basename(input_file)
    for ext in (".asdf", ".fits.gz", ".fits.fz", ".fits", ".fit", ".fts"):
        if name.lower().endswith(ext):
            return name[:-len(ext)] + ".fits"
    return name + ".fits"


def difference_image_files(config_data: dict, section_dir: str, iteration: int) -> list[str]:
    """
    The difference images d_<iteration>_<input name> written by test_difference_images.py in
    section_dir, in the order of the input images: the order of "image_list" if the configuration
    gives one, otherwise sorted by name (as before). With "image_list", every listed image must have
    a difference image.
    """

    prefix = f"d_{iteration:02d}_"
    # Difference images are always FITS: d_<iteration>_<input name with its extension replaced by .fits>

    if "image_list" in config_data:
        files = [f"{section_dir}/{prefix}{output_name(f)}" for f in input_image_files(config_data)]
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} difference images missing from {section_dir}, e.g. {missing[0]}")
        return files

    root = config_data.get("data_root", "")
    files = [f"{section_dir}/{f}" for f in os.listdir(section_dir) if f.startswith(prefix + root) and f.endswith(".fits")]
    files.sort()
    return files


def find_psf_file(config_data: dict, script_file: str,
                  name: str = "wfi_sca01_f146_fovp101_samp10_npsf9.fits") -> str | None:
    """The PSF grid for a run: "psf_file" in the configuration if given, else PSFs/<name> in this package,
    else PSFs/<name> in a copy of the original repository alongside it; None if none exists."""
    if config_data.get("psf_file"):
        f = os.path.expanduser(config_data["psf_file"])
        if not os.path.isfile(f):
            raise FileNotFoundError(f"psf_file {f} not found.")
        return os.path.abspath(f)
    here = os.path.dirname(os.path.abspath(script_file))
    for c in (f"{here}/../PSFs/{name}", f"{here}/../../Dazzle/PSFs/{name}"):
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def write_as_fits(f_name: str, data: np.ndarray, supplementary_data: dict = None, supplementary_header: dict = None,
                  overwrite: bool = True, dtype=np.double) -> None:
    """
    Write an image array to a FITS file.
    If provided, supplementary_data should be a dictionary of image arrays to be saved as extensions.

    dtype is the type used on disk for the primary array and for floating-point extensions.
    The default (double) matches the original code; float32 halves the file size and uint8 is
    appropriate for masks.
    """

    if not f_name.endswith(".fits"):
        f_name += ".fits"

    hdr = fits.Header()
    if supplementary_header is not None:
        for key, value in supplementary_header.items():
            # numpy scalars are not always accepted as header values
            hdr[key] = value.item() if isinstance(value, np.generic) else value

    data_HDU = fits.PrimaryHDU(data.T.astype(dtype), header=hdr)
    HDU_list = fits.HDUList([data_HDU])

    if supplementary_data is not None:
        for key, value in supplementary_data.items():
            value = value.T
            if np.issubdtype(value.dtype, np.floating) and np.issubdtype(np.dtype(dtype), np.floating):
                value = value.astype(dtype)
            HDU = fits.ImageHDU(data=value, name=key)
            HDU_list.append(HDU)

    HDU_list.writeto(f_name, overwrite=overwrite)

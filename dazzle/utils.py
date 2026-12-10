import os
import json
import numpy as np
from astropy.io import fits


def read_config(config_file: str) -> dict:

    with open(config_file) as file:
        config_data = json.load(file)

    for field in ["data_dir", "data_root", "output_dir", "input_xrange", "input_yrange"]:
        if field not in config_data:
            raise Exception(f"Missing field {field} in {config_file}.")

    os.makedirs(config_data["output_dir"], exist_ok=True)

    return config_data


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

import sys
import os
import numpy as np
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import SkyCoord, ICRS
from astropy.wcs import WCS

from context import dazzle, utils

import matplotlib.pyplot as plt


if __name__ == "__main__":

    config_data = utils.read_config(f"{os.path.dirname(__file__)}/{sys.argv[1]}")

    required_fields = ["data_dir", "data_root", "output_dir", "input_xrange", "input_yrange"]
    for f in required_fields:
        if f not in config_data.keys():
            raise ValueError(f"Missing field {f} in configuration file {sys.argv[1]}.")

    if "difference_image_iterations" not in config_data.keys():
        config_data["difference_image_iterations"] = 5

    if "image_splits" not in config_data.keys():
        config_data["image_splits"] = 1

    #
    #   Set up image sections
    #

    section_size_x = (config_data["input_xrange"][1] - config_data["input_xrange"][0]) // config_data["image_splits"]
    section_size_y = (config_data["input_yrange"][1] - config_data["input_yrange"][0]) // config_data["image_splits"]

    x_ranges = []
    y_ranges = []
    labels = []

    for i in range(config_data["image_splits"]):
        for j in range(config_data["image_splits"]):
            x_ranges.append((config_data["input_xrange"][0] + i * section_size_x,
                             config_data["input_xrange"][0] + (i + 1) * section_size_x))
            y_ranges.append((config_data["input_yrange"][0] + j * section_size_y,
                             config_data["input_yrange"][0] + (j + 1) * section_size_y))
            labels.append(f"_{i}_{j}")

    if config_data["image_splits"] == 1:
        labels = [""]

    ulens = np.loadtxt(f"{config_data['data_dir']}/ulens_stars")

    with fits.open(f"{config_data['data_dir']}/{config_data['data_root']}0000.fits") as f:
        wcs = WCS(f[0].header)

    c = SkyCoord(ra=ulens[:, 1] * u.degree, dec=ulens[:, 2] * u.degree, frame=ICRS)

    x, y = wcs.world_to_array_index(c)
    ypixel, xpixel = wcs.world_to_pixel(c)


    x = np.array(x)
    y = np.array(y)

    for x_range, y_range, label in zip(x_ranges, y_ranges, labels):

        p = np.where((x > x_range[0]) & (x < x_range[1]) & (y > y_range[0]) & (y < y_range[1]))[0]

        xxp = x[p]-x_range[0]
        yyp = y[p]-y_range[0]

        xpixelp = xpixel[p]-x_range[0]
        ypixelp = ypixel[p]-y_range[0]

        ind = np.argsort(xxp)

        positions = np.zeros((len(ind), 8))

        for i in ind:
            positions[i, :] = np.array([yyp[i], xxp[i], ulens[p[i]][3], ulens[p[i]][4], ulens[p[i]][1], ulens[p[i]][2], ypixelp[i], xpixelp[i]])

        output_dir = f"{config_data['output_dir']}{label}"

        np.savetxt(f"{output_dir}/positions_vars.txt", positions, fmt="%4d  %4d  %5.2f  %.4f  %.4f  %.4f %.6f %.6f")

        iteration = config_data["difference_image_iterations"]

        with fits.open(f"{output_dir}/a_00_{config_data['data_root']}0144.fits") as f:
            a_im = f[0].data

        #with fits.open(f"{output_dir}/e_{iteration:02d}_{config_data['data_root']}0144.fits") as f:
        #    e_im = f[0].data

        with fits.open(f"{output_dir}/d_{iteration:02d}_{config_data['data_root']}0144.fits") as f:
            d_im = f[0].data

        fig, ax = plt.subplots(1, 3, figsize=(22, 7))
        #ax[0].imshow(e_im, origin="lower", aspect="auto", cmap="viridis", vmin=-3, vmax=3)
        ax[1].imshow(d_im, origin="lower", aspect="auto", cmap="viridis", vmin=-30, vmax=30)
        ax[2].imshow(a_im, origin="lower", aspect="auto", cmap="viridis", vmin=40, vmax=1000)
        ax[0].scatter(y[p] - y_range[0], x[p] - x_range[0], s=80, facecolors='none', edgecolors='r')
        ax[1].scatter(y[p] - y_range[0], x[p] - x_range[0], s=80, facecolors='none', edgecolors='r')
        ax[2].scatter(y[p] - y_range[0], x[p] - x_range[0], s=80, facecolors='none', edgecolors='r')
        plt.savefig(f"{output_dir}/star_positions.png")











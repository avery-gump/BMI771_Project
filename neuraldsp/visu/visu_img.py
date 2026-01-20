import numpy as np
import matplotlib as mpl
import matplotlib.cm as cm

from neuraldsp.convert_torch import convert_from_torch


def colorize(arr, vmin=None, vmax=None, cmap=cm.viridis, return_colorbar=False):
    if vmax is None:
        vmax = np.max(arr)
    if vmin is None:
        vmin = np.min(arr)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    m = cm.ScalarMappable(norm=norm, cmap=cmap)
    color = m.to_rgba(arr)
    color = 255 * color[..., :3]
    color = color.astype(np.uint8)
    if return_colorbar:
        return color, m
    else:
        return color


def color_tof(tof, vmax=2112, return_colorbar=False):
    if not isinstance(tof, np.ndarray):
        tof_ = convert_from_torch(tof, np.ndarray)
    else:
        tof_ = tof

    return colorize(tof_, vmin=0, vmax=vmax, cmap=cm.plasma, return_colorbar=return_colorbar)


def color_error(error_map, vmax=10, return_colorbar=False):
    if not isinstance(error_map, np.ndarray):
        error_map_ = convert_from_torch(error_map, np.ndarray)
    else:
        error_map_ = error_map
    return colorize(error_map_, vmin=0, vmax=vmax, cmap=cm.jet, return_colorbar=return_colorbar)


def color_prob(prob_map, return_colorbar=False):
    error_map_ = convert_from_torch(prob_map, np.ndarray)
    return colorize(error_map_, vmin=0, vmax=1, cmap=cm.seismic, return_colorbar=return_colorbar)


def color_intensity(intensity, vmax=None, return_colorbar=False):
    if not isinstance(intensity, np.ndarray):
        intensity_ = convert_from_torch(intensity, np.ndarray)
    else:
        intensity_ = intensity

    if vmax is None:
        vmax = np.max(intensity_)
    return colorize(intensity_, vmin=0, vmax=vmax, cmap=cm.viridis, return_colorbar=return_colorbar)

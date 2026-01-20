import os
import numpy as np

LIDAR_N_ROWS = 100
LIDAR_N_COLS = 128
LIDAR_N_SAMPLES_HALF = 1344
LIDAR_N_SAMPLES_FULL = 2144

SPEED_OF_LIGHT = 299792458  # m/s
TIME_BIN_NS = 0.266
TOF_TO_M = SPEED_OF_LIGHT * TIME_BIN_NS * 1e-9 / 2

TOF_OFFSET = 38

ROOT_PATH = '/'.join(os.path.abspath(__file__).split('/')[:-2])

DATA_PATH = f'{ROOT_PATH}/data'
CARLA_DATA_PATH = f'{DATA_PATH}/carla'
DIRECTION_FILEPATH = f'{DATA_PATH}/sensor_specs/60deg.npy'
CARLA_DIRECTION_FILEPATH = f'{CARLA_DATA_PATH}/sensor_specs/view_direction_carla_60deg.npy'
MATCHED_FILTER_FILEPATH = f'{CARLA_DATA_PATH}/sensor_specs/matched_filter_values.npy'


BEAM_DIVERGENCE_DEG = 0.135
BEAM_DIVERGENCE_RAD = np.deg2rad(BEAM_DIVERGENCE_DEG)

TENSORBOARD_LOGDIR = f'{ROOT_PATH}/logs'
os.makedirs(TENSORBOARD_LOGDIR, exist_ok=True)

CONFIG_PATH = f'{ROOT_PATH}/configs'
DEFAULT_DSP_CONFIG = f'{CONFIG_PATH}/default_two_stage_dsp.yaml'
DEFAULT_PF_CONFIG = f'{CONFIG_PATH}/baseline_peakfinding.yaml'

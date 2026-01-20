import numpy as np
from torch.utils import data
from neuraldsp.dataset import CarlaFWLDataset
from neuraldsp.settings import TOF_TO_M
from neuraldsp.visu.viewer import FWLViewer
from pyqtgraph.Qt import QtGui, QtWidgets

dataset = CarlaFWLDataset(split='train')
print(f'{dataset.__len__()=}')
input, target = dataset.__getitem__(0)

waveform = input["waveform"]  # (n_rows, n_cols, n_samples)

# Simple peakfinding baseline
sensor_tof = np.argmax(waveform, axis=-1)  # (n_rows, n_cols)
sensor_intensity = np.take_along_axis(waveform, sensor_tof[..., None], axis=-1)[..., 0]
sensor_tof[sensor_intensity < 0.02] = 0
sensor_tof = sensor_tof[..., None]  # (n_rows, n_cols, n_echoes=1)

view_dir = dataset.get_view_dir()  # (n_rows, n_cols, 3)
sensor_pc = sensor_tof[..., None] * view_dir[:, :, None, :] * TOF_TO_M

app = QtWidgets.QApplication([])
app.setStyle("Fusion")
screen = app.primaryScreen()
start_window = FWLViewer(
    waveform,
    sensor_tof,
    sensor_intensity,
    sensor_pc,
    max_intensity=0.1,
    n_echoes=1
)
start_window.show()
app.exit(app.exec())

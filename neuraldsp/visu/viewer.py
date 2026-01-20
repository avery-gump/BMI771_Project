import os
import numpy as np
from PyQt5.QtWidgets import (
    QDesktopWidget,
    QApplication,
    QMainWindow,
    QWidget,
    QGridLayout,
    QPushButton,
    QSlider,
    QLineEdit,
    QLabel,
)
from PyQt5.QtGui import QVector3D, QIntValidator, QDoubleValidator, QFont
from PyQt5.QtCore import Qt, QRectF, QRect, QPoint
from PyQt5.QtGui import QVector3D, QImage, QPainter
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from matplotlib.colors import BASE_COLORS
from neuraldsp.settings import LIDAR_N_COLS, LIDAR_N_ROWS
from neuraldsp.visu.visu_img import colorize


class ImageView(pg.ImageView):
    def __init__(self, n_rows, n_cols, with_roi=False, cmap="viridis"):
        super().__init__()
        self.with_roi = with_roi
        self.n_rows = n_rows
        self.n_cols = n_cols

        self.i_row = 0
        self.i_col = 0

        self.setPredefinedGradient(cmap)
        if with_roi:
            self.roi_pixel = pg.ROI([0, 0], [1, 1], movable=False)
            self.roi_pixel.setPen("w", width=3)
            self.addItem(self.roi_pixel)
            self.roi_pixel.setPos(self.i_col, self.i_row)
            self.getImageItem().mouseClickEvent = self.move_cursor_click
            self.keyPressEvent = self.move_cursor_keys

    def move_cursor_click(self, clickEvent):
        if clickEvent.button() == Qt.MouseButton.LeftButton:
            self.i_col = int(clickEvent.pos().x())
            self.i_row = int(clickEvent.pos().y())
            self.set_indicator()

    def move_cursor_keys(self, keyEvent):
        i_row, i_col = self.i_row, self.i_col
        if keyEvent.key() == Qt.Key_Left:
            i_col = i_col - 1
        elif keyEvent.key() == Qt.Key_Right:
            i_col = i_col + 1
        elif keyEvent.key() == Qt.Key_Down:
            i_row = i_row + 1
        elif keyEvent.key() == Qt.Key_Up:
            i_row = i_row - 1
        else:
            pass
        self.i_col = np.clip(i_col, 0, self.n_cols - 1)
        self.i_row = np.clip(i_row, 0, self.n_rows - 1)
        self.set_indicator()

    def set_indicator(self):
        self.roi_pixel.setPos(self.i_col, self.i_row)

    def get_cursor(self):
        return self.i_row, self.i_col

    def set_image(self, image):
        """
        image (n_rows, n_cols, n_echoes)
        """
        print(f"{image.shape=}")
        self.setImage(np.transpose(image), autoLevels=True, levels=None, levelMode="mono")

    def signal_roi_change_finished(self):
        return self.roi_pixel.sigRegionChangeFinished


class PointCloudViewer(gl.GLViewWidget):
    def __init__(self, distance=10, elevation=-77, azimuth=9, pos_x=0, pos_y=0, pos_z=0):
        super().__init__()
        self.setBackgroundColor("k")
        self.setMouseTracking(True)

        self.pos_x = pos_x
        self.pos_y = pos_y
        self.pos_z = pos_z

        self.setCameraPosition(
            pos=QVector3D(pos_x, pos_y, pos_z),
            distance=distance,
            elevation=elevation,
            azimuth=azimuth,
        )
        self.start_distance = distance
        self.start_elevation = elevation
        self.start_azimuth = azimuth

        self.keyPressEvent = self.move_camera_keys

    def print_camera_pos(self):
        center = self.opts["center"]
        distance = self.opts["distance"]
        elevation = self.opts["elevation"]
        azimuth = self.opts["azimuth"]

        # print(f"{center=}, {distance=}, {elevation=}, {azimuth=}")
        pos_x, pos_y, pos_z = center[0], center[1], center[2]
        pos = dict(pos_x=pos_x, pos_y=pos_y, pos_z=pos_z, distance=distance, elevation=elevation, azimuth=azimuth)
        print(f"{pos=}")

    def move_camera_keys(self, keyEvent):
        if keyEvent.key() == Qt.Key_Space:
            self.pos_x = self.pos_y = self.pos_z = 0
            self.opts["distance"] = self.start_distance
            self.opts["elevation"] = self.start_elevation
            self.opts["azimuth"] = self.start_azimuth
        elif keyEvent.key() == Qt.Key_W:
            self.pos_z += 2.0
        elif keyEvent.key() == Qt.Key_S:
            self.pos_z -= 2.0
        elif keyEvent.key() == Qt.Key_D:
            self.pos_x -= 1.0
        elif keyEvent.key() == Qt.Key_A:
            self.pos_x += 1.0
        elif keyEvent.key() == Qt.Key_F:
            self.pos_y -= 1.0
        elif keyEvent.key() == Qt.Key_R:
            self.pos_y += 1.0
        else:
            pass

        self.setCameraPosition(
            pos=QVector3D(self.pos_x, self.pos_y, self.pos_z),
            distance=self.opts["distance"],
            elevation=self.opts["elevation"],
            azimuth=self.opts["azimuth"],
        )
        # self.print_camera_pos()

    def save_screenshot(self, save_path=None, filename="pointcloud.png"):
        assert os.path.exists(save_path), f"{save_path=}"

        full_path = os.path.join(save_path, filename)

        qimage =  self.readQImage()
        qimage.save(full_path)



class FWLViewer(QMainWindow):
    def __init__(
        self,
        waveform,
        tof_image,
        tot_image,
        pointcloud,
        max_intensity=255,
        n_echoes=4,
        gt_pointcloud=None,
        gt_colors=None,
        window_title=None,
    ) -> None:
        super().__init__()

        self.n_rows = LIDAR_N_ROWS
        self.n_cols = LIDAR_N_COLS
        self.n_echoes = n_echoes
        self.max_intensity = max_intensity

        self.tof_image = tof_image  # (n_rows, n_cols, n_echoes)
        self.tot_image = tot_image  # (n_rows, n_cols, n_echoes)
        self.waveform = waveform  # (n_rows, n_cols, n_samples)
        self.pointcloud = pointcloud  # (n_rows, n_cols, n_echoes, 3)

        self.gt_pointcloud = gt_pointcloud
        self.gt_colors = gt_colors

        self.echo_colors = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [0, 125, 125, 255],
            [125, 125, 0, 255],
        ]

        self.i_row = 0
        self.i_col = 0

        self.setWindowTitle(window_title)

        self.centerWidget = QWidget()
        self.setCentralWidget(self.centerWidget)
        self.layout = QGridLayout()
        self.centerWidget.setLayout(self.layout)

        self.image_viewer = ImageView(self.n_rows, self.n_cols, with_roi=True, cmap="plasma")
        self.image_viewer.set_image(self.tof_image)
        self.image_viewer.signal_roi_change_finished().connect(self.selected_pixel_changed)

        self.pointcloud_viewer = PointCloudViewer()

        self.histogram_window = pg.PlotWidget()
        self.histogram_window_plot = self.histogram_window.plot()
        self.histogram_window_plot.setPen([255, 255, 255, 255], width=1)

        self.tof_indicators = []
        for i_echo in range(self.n_echoes):
            indicator = self.histogram_window.plot()
            color = self.echo_colors[i_echo]
            indicator.setPen(color, width=1)
            self.tof_indicators.append(indicator)

        self.row = 0
        self.layout.addWidget(self.image_viewer, self.row, 0, 1, 2)
        self.layout.addWidget(self.pointcloud_viewer, self.row, 2, 1, 2)

        self.row += 1
        self.layout.addWidget(self.histogram_window, self.row, 0, 1, 4)

        self.selected_pixel_changed()

    def plot_selected_histogram(self):
        selected_histogram = self.waveform[self.i_row, self.i_col, :]
        self.histogram_window_plot.setData(selected_histogram)

    def plot_tof_indicator(self):
        tofs = self.tof_image[self.i_row, self.i_col, :]
        max_val = np.max(self.waveform[self.i_row, self.i_col, :])
        for i_echo in range(self.n_echoes):
            tof = tofs[i_echo]
            self.tof_indicators[i_echo].setData([tof, tof], [0, max_val])

    def print_tofs(self):
        tofs = self.tof_image[self.i_row, self.i_col, :]
        print(f"XXXXXXXX {self.i_row=}, {self.i_col=} XXXXXXXXX")
        print(f"{tofs=}")
        print(f"XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

    def plot_pointcloud(self):
        self.pointcloud_viewer.clear()
        xyz = self.pointcloud.reshape(-1, 3)
        color = self.tot_image.reshape(-1)
        color = colorize(color, vmin=0, vmax=self.max_intensity) / 255
        mesh = gl.GLScatterPlotItem(pos=xyz, size=10, color=color)
        mesh.setGLOptions("translucent")
        self.pointcloud_viewer.addItem(mesh)

        echos = self.pointcloud[self.i_row, self.i_col, :, :3]
        for i_echo in range(self.n_echoes):
            mesh = gl.GLScatterPlotItem(pos=echos[i_echo, :], size=20, color=self.echo_colors[i_echo])
            mesh.setGLOptions("translucent")
            self.pointcloud_viewer.addItem(mesh)

        if (self.gt_pointcloud is not None) and (self.gt_colors is not None):
            mesh = gl.GLScatterPlotItem(pos=self.gt_pointcloud, size=3, color=self.gt_colors)
            mesh.setGLOptions("translucent")
            self.pointcloud_viewer.addItem(mesh)

    def selected_pixel_changed(self):
        self.i_row, self.i_col = self.image_viewer.get_cursor()
        self.plot_selected_histogram()
        self.plot_tof_indicator()
        self.plot_pointcloud()
        self.print_tofs()


class FWLViewerResults(QMainWindow):
    def __init__(
        self,
        waveform,
        pointclouds,
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 125, 125]],
        window_title=None,
    ) -> None:
        super().__init__()

        self.n_rows = LIDAR_N_ROWS
        self.n_cols = LIDAR_N_COLS
        self.n_echoes = 4

        self.waveform = waveform  # (n_rows, n_cols, n_echoes)
        self.pointclouds = pointclouds  # list of (n_rows, n_cols, n_echoes, 3)
        self.colors = colors

        self.tof_images = []
        for pc in self.pointclouds:
            print(f"{pc.shape=}")
            self.tof_images.append(np.linalg.norm(pc, axis=-1))

        self.i_row = 0
        self.i_col = 0

        self.setWindowTitle(window_title)

        self.centerWidget = QWidget()
        self.setCentralWidget(self.centerWidget)
        self.layout = QGridLayout()
        self.centerWidget.setLayout(self.layout)

        self.image_viewer = ImageView(self.n_rows, self.n_cols, with_roi=True, cmap="plasma")
        self.image_viewer.set_image(self.tof_images[0])
        self.image_viewer.signal_roi_change_finished().connect(self.selected_pixel_changed)

        self.pointcloud_viewer = PointCloudViewer()

        self.histogram_window = pg.PlotWidget()
        self.histogram_window_plot = self.histogram_window.plot()
        self.histogram_window_plot.setPen([255, 255, 255, 255], width=1)

        self.tof_indicators = []
        for i in range(len(self.pointclouds)):
            tof_indicators = []
            for i_echo in range(self.n_echoes):
                indicator = self.histogram_window.plot()
                color = self.colors[i]
                indicator.setPen(color, width=1)
                tof_indicators.append(indicator)
            self.tof_indicators.append(tof_indicators)

        self.row = 0
        self.layout.addWidget(self.image_viewer, self.row, 0, 1, 2)
        self.layout.addWidget(self.pointcloud_viewer, self.row, 2, 1, 2)

        self.row += 1
        self.layout.addWidget(self.histogram_window, self.row, 0, 1, 4)

        self.selected_pixel_changed()

    def plot_selected_histogram(self):
        selected_histogram = self.waveform[self.i_row, self.i_col, :]
        self.histogram_window_plot.setData(selected_histogram)

    def plot_tof_indicator(self):
        max_val = np.max(self.waveform[self.i_row, self.i_col, :])
        for tof_img, tof_indicator in zip(self.tof_images, self.tof_indicators):
            for i_echo in range(self.n_echoes):
                tof = tof_img[self.i_row, self.i_col, i_echo]
                tof_indicator[i_echo].setData([tof, tof], [0, max_val])

    def print_tofs(self):
        print(f"XXXXXXXX {self.i_row=}, {self.i_col=} XXXXXXXXX")
        for tof in self.tof_images:
            print(tof[self.i_row, self.i_col, : self.n_echoes])
        print(f"XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

    def plot_pointcloud(self):
        self.pointcloud_viewer.clear()

        for i, pc in enumerate(self.pointclouds):
            xyz = pc.reshape(-1, 3)
            color = self.colors[i]
            color = np.ones_like(xyz) * color / 255.0
            mesh = gl.GLScatterPlotItem(pos=xyz, size=5, color=color)
            self.pointcloud_viewer.addItem(mesh)

            echos = pc[self.i_row, self.i_col, :, :3]
            for i_echo in range(self.n_echoes):
                mesh = gl.GLScatterPlotItem(pos=echos[i_echo, :], size=20, color=color)
                mesh.setGLOptions("translucent")
                self.pointcloud_viewer.addItem(mesh)

    def selected_pixel_changed(self):
        self.i_row, self.i_col = self.image_viewer.get_cursor()
        self.plot_selected_histogram()
        self.plot_tof_indicator()
        self.plot_pointcloud()
        self.print_tofs()

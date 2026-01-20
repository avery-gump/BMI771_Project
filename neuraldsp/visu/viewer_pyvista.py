import os
import pyvista as pv
import numpy as np
from fw_lidar.settings import BEAM_DIVERGENCE_DEG

CAM_POS = {
    "position": (-1.0036200884148776, 10.324586181531245, -13.36929696460478),
    "focal_point": (-3.015590003805007, -0.9788637904423543, 39.569762391702376),
    "view_up": (-0.006567280544666827, 0.977985791548201, 0.20856812401727762),
}


def create_cone(start_pos, direction, angle, height):
    # Normalize the direction vector
    direction = direction / np.linalg.norm(direction)

    # Calculate the radius of the base of the cone
    radius = np.tan(np.radians(angle / 2)) * height

    # Create a cone with tip at (0, 0, 0) and height along z-axis
    cone = pv.Cone(center=(0, 0, height / 2), direction=(0, 0, -1), height=height, radius=radius, resolution=32)

    # Rotate the cone to align with the direction vector
    rotation_axis = np.cross([0, 0, 1], direction)
    rotation_angle = np.arccos(np.dot([0, 0, 1], direction))
    rotation_matrix = pv.transformations.axis_angle_rotation(rotation_axis, np.degrees(rotation_angle))
    cone.transform(rotation_matrix)

    # Translate the cone to the starting position
    cone.translate(start_pos)

    return cone


class ViewerPyVista:
    def __init__(
        self,
        position=CAM_POS["position"],
        focal_point=CAM_POS["focal_point"],
        view_up=CAM_POS["view_up"],
        save_path=os.getcwd(),
        filename="screenshot.png",
        off_screen=False,
    ):
        self.plotter = pv.Plotter(off_screen=off_screen)
        self.cam_pos = dict(position=position, focal_point=focal_point, view_up=view_up)
        self.set_camera_position(**self.cam_pos)

        self.save_path = save_path
        self.filename = filename

        self.plotter.add_key_event("p", self.print_camera_position)
        self.plotter.add_key_event("s", self.save_screenshot)

        self.plotter.set_background("white", top="white")  # Set to white first
        self.plotter.set_background(None)  # Then set to None for transparency

    def set_camera_position(self, position, focal_point, view_up):
        self.plotter.camera_position = [position, focal_point, view_up]
        print(f"Camera position set to: {self.plotter.camera_position}")

    def print_camera_position(self):
        camera_position = self.plotter.camera_position
        cam = {
            "position": camera_position[0],
            "focal_point": camera_position[1],
            "view_up": camera_position[2],
        }
        print(f"{cam=}")

    def save_screenshot(self, transparent=True):
        assert os.path.exists(self.save_path), f"{self.save_path=}"

        full_path = os.path.join(self.save_path, self.filename)
        print(f'Saving scrrenshot in {full_path}')
        self.plotter.screenshot(full_path, transparent_background=transparent)

    def add_point_cloud(self, pc, color, point_size=5):
        pcv = pv.PolyData(pc)
        pcv["colors"] = color
        self.plotter.add_points(pcv, render_points_as_spheres=True, rgb=True, point_size=point_size)

    def add_cone(
        self, direction, dist, color, opacity=0.5, start_pos=np.asarray([0, 0, 0]), angle=3 * BEAM_DIVERGENCE_DEG
    ):
        cone = create_cone(start_pos, direction, angle, dist)
        self.plotter.add_mesh(cone, color, opacity=0.5)

    def show(self):
        self.plotter.show()

    def close(self):
        self.plotter.close()

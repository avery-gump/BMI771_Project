import os
import copy
import torch
import numpy as np
from torch.utils.data import Dataset, dataset
from neuraldsp.convert_torch import convert_from_torch
from neuraldsp.settings import CARLA_DATA_PATH, CARLA_DIRECTION_FILEPATH


# def generate_echo_proposal_gt(gt_tof, n_samples, downsample_ratio, debug=False):
#     """
#     gt_tof: (n_rows, n_cols, n_echos)

#     target_offset: (n_rows, n_cols, n_sampled_down, 1)
#     target_classification: (n_rows, n_cols, n_sampled_down, 2)
#     """

#     gt_tof_ = convert_from_torch(copy.deepcopy(gt_tof), np.ndarray)
#     gt_tof_ = np.clip(gt_tof_, 0, n_samples - 1)

#     n_rows, n_cols, n_echos = gt_tof_.shape
#     n_samples_down = n_samples // downsample_ratio

#     is_object = np.zeros((n_rows, n_cols, n_samples_down))
#     target_offset = np.zeros((n_rows, n_cols, n_samples_down))

#     gt_tof_down = (gt_tof_ // downsample_ratio).astype(int)  # (n_rows, n_cols, n_echos)
#     offset = (
#         gt_tof_ % downsample_ratio
#     ) / downsample_ratio  # (n_rows, n_cols, n_echos)

#     for i_row in range(n_rows):
#         for i_col in range(n_cols):
#             for i_echo in range(n_echos):
#                 tof = gt_tof_down[i_row, i_col, i_echo]
#                 if tof > 0:
#                     is_object[i_row, i_col, tof] = 1
#                     target_offset[i_row, i_col, tof] = offset[i_row, i_col, i_echo]

#     target_offset = torch.from_numpy(target_offset).float()
#     is_object = torch.from_numpy(is_object).float().unsqueeze(0)
#     target_classification = torch.cat([is_object, 1 - is_object]).permute(1, 2, 3, 0)

#     target_offset = target_offset.view(n_rows, n_cols, n_samples_down, 1)
#     target_classification = target_classification.view(
#         n_rows, n_cols, n_samples_down, 2
#     )

#     return target_offset, target_classification
def generate_echo_proposal_gt(gt_tof, sensor_tof, debug=False):
    """
    gt_tof: (n_rows, n_cols, n_echos) - The true continuous ToF values
    sensor_tof: (n_rows, n_cols) - The integer argmax bin of the waveform

    target_offset: (n_rows, n_cols, 1, 1)
    target_classification: (n_rows, n_cols, 1, 2)
    """
    gt_tof_ = copy.deepcopy(gt_tof)
    if torch.is_tensor(gt_tof_):
        gt_tof_ = gt_tof_.cpu().numpy()
        
    sensor_tof_ = copy.deepcopy(sensor_tof)
    if torch.is_tensor(sensor_tof_):
        sensor_tof_ = sensor_tof_.cpu().numpy()

    n_rows, n_cols, n_echos = gt_tof_.shape
    n_samples_down = 1 

    is_object = np.zeros((n_rows, n_cols, n_samples_down))
    target_offset = np.zeros((n_rows, n_cols, n_samples_down))

    for i_row in range(n_rows):
        for i_col in range(n_cols):
            true_tof = gt_tof_[i_row, i_col, 0] # Taking the primary echo
            argmax_bin = sensor_tof_[i_row, i_col]
            
            if true_tof > 0:
                is_object[i_row, i_col, 0] = 1
                
                # Calculate the residual (how far the true peak is from the argmax)
                residual = true_tof - argmax_bin
                
                # Clamp the residual just in case the true ToF is somehow wildly 
                # outside our 11-bin window, to prevent targets outside [0, 1]
                residual = np.clip(residual, -5.0, 5.0)
                
                # Normalize from [-5, 5] range to [0, 1] range for BCE/SmoothL1 Loss
                target_offset[i_row, i_col, 0] = (residual + 5.0) / 10.0

    target_offset = torch.from_numpy(target_offset).float()
    is_object = torch.from_numpy(is_object).float().unsqueeze(0)
    target_classification = torch.cat([is_object, 1 - is_object]).permute(1, 2, 3, 0)

    target_offset = target_offset.view(n_rows, n_cols, n_samples_down, 1)
    target_classification = target_classification.view(n_rows, n_cols, n_samples_down, 2)

    return target_offset, target_classification

class CarlaFWLDataset(Dataset):
    def __init__(
        self,
        split,
        root_path=CARLA_DATA_PATH,
        direction_filepath=CARLA_DIRECTION_FILEPATH,
        n_patchsize=64,
        normalize_waveform=True,
        n_samples_max=2112,
        center_fov_only=True,
    ):
        self.root_path = root_path

        with open(f"{root_path}/splits/{split}.txt", "r") as file:
            self.frames = file.readlines()
        self.frames = [string.strip() for string in self.frames]

        self.normalize_waveform = normalize_waveform
        self.n_samples_max = n_samples_max

        self.center_fov_only = center_fov_only
        self.center_row_up = 30
        self.center_row_down = 69

        self.view_dir = np.load(direction_filepath)
        if self.center_fov_only:
            self.view_dir = self.view_dir[
                    self.center_row_up : self.center_row_down + 1, ...
                ]

        self.n_patchsize = n_patchsize

    def get_view_dir(self):
        return self.view_dir

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        return self.getitem_from_frame(frame)

    # def getitem_from_frame(self, frame):
    #     waveform = np.load(f"{self.root_path}/waveform_8bit/{frame}.npy")
    #     waveform = waveform.astype(np.float32)
    #     waveform = waveform[..., : self.n_samples_max]
    #     if self.normalize_waveform:
    #         waveform /= 255.0

    #     n_samples = waveform.shape[-1]

    #     centroid_tof = np.load(f"{self.root_path}/centroid_tof/{frame}.npz")['arr_0']

    #     # patch_offset, patch_class = generate_echo_proposal_gt(
    #     #     torch.from_numpy(centroid_tof), n_samples, self.n_patchsize
    #     # )

    #     patch_offset, patch_class = generate_echo_proposal_gt(
    #         torch.from_numpy(centroid_tof), n_samples
    #     )
    #     patch_offset = patch_offset.numpy()
    #     patch_class = patch_class.numpy()
    
    #     if self.center_fov_only:
    #         centroid_tof = centroid_tof[self.center_row_up : self.center_row_down + 1, ...]
    #         patch_class = patch_class[self.center_row_up : self.center_row_down + 1, ...]
    #         patch_offset = patch_offset[self.center_row_up : self.center_row_down + 1, ...]
    #         waveform = waveform[self.center_row_up : self.center_row_down + 1, ...]

    #     input = {
    #         "framedir": frame,
    #         "waveform": waveform.astype(np.float32),
    #     }
        
    #     target = {
    #         "centroid_tof": centroid_tof.astype(np.float32),
    #         "patch_class": patch_class.astype(np.float32),
    #         "patch_offset": patch_offset.astype(np.float32),
    #     }

    #     return input, target

    def getitem_from_frame(self, frame):
        waveform = np.load(f"{self.root_path}/waveform_8bit/{frame}.npy")
        waveform = waveform.astype(np.float32)
        waveform = waveform[..., : self.n_samples_max]
        if self.normalize_waveform:
            waveform /= 255.0

        centroid_tof = np.load(f"{self.root_path}/centroid_tof/{frame}.npz")['arr_0']

        # --- UPDATE 1: Calculate sensor_tof (argmax) ---
        sensor_tof = np.argmax(waveform, axis=-1)

        # --- UPDATE 2: Pass sensor_tof instead of n_samples ---
        patch_offset, patch_class = generate_echo_proposal_gt(
            torch.from_numpy(centroid_tof), torch.from_numpy(sensor_tof)
        )
        
        # Ensure they are numpy arrays for the cropping step
        if torch.is_tensor(patch_offset):
            patch_offset = patch_offset.numpy()
        if torch.is_tensor(patch_class):
            patch_class = patch_class.numpy()

        if self.center_fov_only:
            centroid_tof = centroid_tof[self.center_row_up : self.center_row_down + 1, ...]
            patch_class = patch_class[self.center_row_up : self.center_row_down + 1, ...]
            patch_offset = patch_offset[self.center_row_up : self.center_row_down + 1, ...]
            waveform = waveform[self.center_row_up : self.center_row_down + 1, ...]
            # Crop sensor_tof identically
            sensor_tof = sensor_tof[self.center_row_up : self.center_row_down + 1, ...]

        input = {
            "framedir": frame,
            "waveform": waveform.astype(np.float32),
            # --- UPDATE 3: Export sensor_tof for downstream mapping ---
            "sensor_tof": sensor_tof.astype(np.float32), 
        }
        
        target = {
            "centroid_tof": centroid_tof.astype(np.float32),
            "patch_class": patch_class.astype(np.float32),
            "patch_offset": patch_offset.astype(np.float32),
        }

        return input, target
def test():

    import matplotlib.pyplot as plt

    dataset = CarlaFWLDataset(split='train')
    print(f'{dataset.__len__()=}')
    input, target = dataset.__getitem__(0)
    print(f'{input["framedir"]=}')

    centroid_tof = target["centroid_tof"]
    patch_class = target["patch_class"]
    patch_offset = target["patch_offset"]
    waveform = input["waveform"]

    print(f'{waveform.shape=}')
    print(f'{centroid_tof.shape=}')
    print(f'{patch_offset.shape=}')
    print(f'{patch_class.shape=}')

    r, c = 20, 100
    print(f'{centroid_tof[r, c, :]=}')

    plt.subplot(411)
    plt.title('ToF bin idx')
    plt.imshow(centroid_tof[..., 0])
    plt.plot(c, r, 'ro')
    plt.subplot(412)
    plt.title('waveform')
    plt.plot(waveform[r, c, :])
    y = np.max(waveform[r, c, :])
    for x in centroid_tof[r, c, :]:
        if x == 0:
            continue
        plt.plot([x, x], [0, y])
    plt.subplot(413)
    plt.title('target class score')
    plt.plot(patch_class[r, c, :])
    plt.subplot(414)
    plt.title('target offset')
    plt.plot(patch_offset[r, c, :])

    plt.show()


if __name__ == "__main__":
    test()

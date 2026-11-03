import os
import zipfile
root = "/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla"
import glob
import tqdm
import numpy as np

# for folder in tqdm.tqdm(os.listdir(root)):

#     zip_path = glob.glob(os.path.join(root,folder,"*.zip"))[0]
#     extract_path = os.path.join(root,folder)
    
#     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#         # This extracts everything to the folder specified
#         zip_ref.extractall(extract_path)



# for folder in os.listdir(root):
#     if folder.startswith("waveform_8bit_"):
#         for file in os.listdir(os.path.join(root,folder)):
#             os.rename(os.path.join(root,folder,file),os.path.join(root,"waveform_8bit",file))

# gt_tof = "/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/gt_tof/gt_tof"
# for file in os.listdir(gt_tof):
#     os.rename(os.path.join(gt_tof,file),os.path.join("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/gt_tof",file))

# cent_tof = "/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/centroid_tof/centroid_tof"
# for file in os.listdir(cent_tof):
#     os.rename(os.path.join(cent_tof,file),os.path.join("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/centroid_tof",file))
    
arr = np.load("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/waveform_8bit/Town01_Opt-scene1-frame0.npy")
print(arr.shape)
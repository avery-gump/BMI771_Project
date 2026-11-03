import numpy as np
import matplotlib.pyplot as plt



#gt_tof = np.load("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/waveform_8bit/Town01_Opt-scene1-frame10.npy")
gt_tof = np.load("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/NeuralLidarDSP/data/carla/gt_tof/Town01_Opt-scene1-frame10.npz")["arr_0"]

print(gt_tof.shape)
#plt.plot(gt_tof[50,10,:])
plt.imshow(gt_tof[:,:,1])
plt.savefig("/nobackup2/gump/mitsubaTOFScattering/NeuralLiDARDSP/test3.png")
plt.close()

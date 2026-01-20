import torch
import argparse
import numpy as np
from neuraldsp.load_cfg import load_cfg
from neuraldsp.convert_torch import to_cpu
from neuraldsp.dataset import CarlaFWLDataset
from neuraldsp.networks.neural_dsp_swinunet import NeuralDSP
from neuraldsp.visu.viewer import FWLViewerResults
from pyqtgraph.Qt import QtGui, QtWidgets

def view(ckpt_path, cfg_path, frame="Town01_Opt-scene26-frame70"):

    test_dataset = CarlaFWLDataset(split="test")
    view_dir = test_dataset.get_view_dir()
    input, target = test_dataset.getitem_from_frame(frame)

    cfg = load_cfg(cfg_path)
    model_cfg = cfg["Network"]
    model = NeuralDSP(**model_cfg["params"])
    model.load_state_dict(torch.load(ckpt_path))
    model.cuda()
    model.eval()

    # Pred pc
    waveform = input["waveform"]  # (n_rows, n_cols, n_samples)
    waveform_cuda = torch.from_numpy(waveform)[None, ..., None]
    waveform_cuda = waveform_cuda.cuda()
    with torch.no_grad():
        output = model(waveform_cuda)
    output = to_cpu(output)
    pred_tof = output["tof"]
    pred_score = output["patch_class"][..., 0]
    pred_tof[pred_score < 0.5] = 0  # (b, n_rows, n_cols, n_patches, 1)
    sort_idx = torch.argsort(-pred_score, dim=-1)
    pred_tof_sorted = torch.take_along_dim(pred_tof, sort_idx[..., None], dim=-2)
    pred_pc = pred_tof_sorted[0, ...] * view_dir[:, :, None, :]  # (n_rows, n_cols, n_patches, 3)

    # GT pc
    centroid_tof = target["centroid_tof"]  # (n_rows, n_cols, n_echoes)
    gt_pc = centroid_tof[..., None] * view_dir[:, :, None, :]  # (n_rows, n_cols, n_echoes, 3)

    # pc must be in TOF units
    app = QtWidgets.QApplication([])
    app.setStyle("Fusion")
    start_window = FWLViewerResults(
        waveform=waveform,
        # pointclouds=[gt_pc, pred_pc_db, pred_pc_neural],
        pointclouds=[gt_pc, pred_pc],
        window_title=frame,
    )
    start_window.show()
    app.exit(app.exec())

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="name")
    parser.add_argument("--cfg_path", type=str, required=True, help="name")
    args = parser.parse_args()
    view(args.ckpt_path, args.cfg_path)

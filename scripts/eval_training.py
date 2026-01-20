import argparse
import random
import numpy as np
import pprint
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
from neuraldsp.dataset import CarlaFWLDataset
from neuraldsp.load_cfg import load_cfg
from neuraldsp.convert_torch import to_cuda
from neuraldsp.networks.neural_dsp_swinunet import NeuralDSP
from neuraldsp.metrics_pc_gpu import eval_metrics, average_dict_list_batched
from neuraldsp.settings import TOF_TO_M

torch.manual_seed(1)
random.seed(1)
np.random.seed(1)

def prepare_for_eval(output, target, view_dir):
    pred_tof = output["tof"]
    pred_score = output["patch_class"][..., 0]
    pred_tof[pred_score < 0.5] = 0  # (b, n_rows, n_cols, n_patches, 1)

    sort_idx = torch.argsort(-pred_score, dim=-1)

    pred_score_sorted = torch.take_along_dim(pred_score, sort_idx, dim=-1)
    pred_tof_sorted = torch.take_along_dim(pred_tof, sort_idx[..., None], dim=-2)
    centroid_tof = target["centroid_tof"]  # (b, n_rows, n_cols, n_queries)

    gt_pc = (
        centroid_tof[..., None] * view_dir[None, :, :, None, :]
    )  # (b, n_rows, n_cols, n_queries, 3)
    pred_pc = (
        pred_tof_sorted * view_dir[None, :, :, None, :]
    )  # (b, n_rows, n_cols, n_patches, 3)

    return gt_pc, pred_pc, pred_score_sorted, pred_tof_sorted, centroid_tof


def eval_model(ckpt_path, cfg_path):

    test_dataset = CarlaFWLDataset(split="test")
    test_dataloader = DataLoader(test_dataset, batch_size=1)

    cfg = load_cfg(cfg_path)
    model_cfg = cfg["Network"]
    model = NeuralDSP(**model_cfg["params"])
    model.load_state_dict(torch.load(ckpt_path))
    model.cuda()
    model.eval()

    view_dir = torch.from_numpy(test_dataset.get_view_dir()).float().cuda()

    metrics = []
    for input, target in tqdm(test_dataloader):
        waveform = input["waveform"]
        with torch.no_grad():
            input, target = to_cuda(input), to_cuda(target)
            output = model.forward(input["waveform"].unsqueeze(-1))
            gt_pc, pred_pc, pred_score, pred_tof, centroid_tof = prepare_for_eval(
                output, target, view_dir
            )
            metrics.append(eval_metrics(gt_pc, pred_pc))

    avg_metrics = average_dict_list_batched(metrics)
    for k, v in avg_metrics.items():
        if ("chamfer" in k) or ("distance" in k):
            v *= TOF_TO_M
            avg_metrics[k] = v
    pprint.pprint(avg_metrics)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="name")
    parser.add_argument("--cfg_path", type=str, required=True, help="name")
    args = parser.parse_args()
    eval_model(args.ckpt_path, args.cfg_path)

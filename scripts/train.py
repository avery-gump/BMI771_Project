import os
import torch
import argparse
import numpy as np
import random
from torch.utils.data import DataLoader
from neuraldsp.networks.neural_dsp_swinunet import NeuralDSP, criterion_class_offset
from neuraldsp.dataset import CarlaFWLDataset
from neuraldsp.settings import CONFIG_PATH
from neuraldsp.load_cfg import load_cfg
from neuraldsp.convert_torch import to_cuda, to_cpu
from neuraldsp.logger import Logger
from neuraldsp import metrics_pc_gpu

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


def log_images(output, target, view_dir, logger, step, frame):

    gt_pc, pred_pc, pred_score, pred_tof, centroid_tof = prepare_for_eval(
        output, target, view_dir
    )
    assert gt_pc.shape[0] == 1

    pred_tof = to_cpu(pred_tof)
    pred_score = to_cpu(pred_score)
    centroid_tof = to_cpu(centroid_tof)
    tof_to_plot = torch.cat([pred_tof[0, ..., 0, 0], centroid_tof[0, ..., 0]], dim=1)
    logger.log_tof_map(tof_to_plot, step, f"tof/{frame}")
    logger.log_prob_map(pred_score[0, ..., 0], step, f"score/{frame}")


def eval_metrics_batched(output, target, view_dir):
    gt_pc, pred_pc, pred_score, pred_tof, centroid_tof = prepare_for_eval(
        output, target, view_dir
    )
    metrics_batched = metrics_pc_gpu.eval_metrics(gt_pc, pred_pc)
    return metrics_batched


def train(name, cfg_name):

    cfg_path = f"{CONFIG_PATH}/{cfg_name}"
    assert os.path.exists(cfg_path), f"{cfg_path} does not exist"

    cfg = load_cfg(cfg_path)
    batch_size = cfg["Training"]["batch_size"]
    lr = cfg["Training"]["lr"]

    train_dataset = CarlaFWLDataset(split="train")
    val_dataset = CarlaFWLDataset(split="val")
    test_dataset = CarlaFWLDataset(split="test")

    model_cfg = cfg["Network"]
    model = NeuralDSP(**model_cfg["params"])
    model.train()
    model.cuda()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    view_dir = torch.from_numpy(train_dataset.get_view_dir())
    view_dir = view_dir.cuda()

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=8)
    val_dataloader = DataLoader(val_dataset, batch_size=1)
    test_dataloader = DataLoader(test_dataset, batch_size=10)

    logger = Logger(experiment_name=name)
    logger.log_cfg(cfg_path)

    step = 0
    for epoch in range(80):
        for input, target in train_dataloader:
            optimizer.zero_grad()

            input = to_cuda(input)
            target = to_cuda(target)

            waveform = input["waveform"].unsqueeze(-1)
            output = model.forward(waveform)

            loss_all = criterion_class_offset(
                output, target, loss_class_weight=1.0, loss_offset_weight=0.1
            )
            loss = loss_all["loss"]

            loss.backward()
            optimizer.step()

            if step % 100 == 0:
                print(f"{step=}: {loss=}, {loss_all=}")
                logger.log_scalar_metrics(loss_all, step, "train")

            step += 1

        # # ## End of epoch ####
        with torch.no_grad():
            model.eval()

            metrics = []
            for input, target in val_dataloader:
                frame = input["framedir"]
                input, target = to_cuda(input), to_cuda(target)
                output = model.forward(input["waveform"].unsqueeze(-1))
                log_images(output, target, view_dir, logger, epoch, frame)
                metrics.append(eval_metrics_batched(output, target, view_dir))
                logger.log_scalar_metrics(
                    metrics_pc_gpu.average_dict_list_batched(metrics), epoch, "val"
                )

            metrics = []
            for input, target in test_dataloader:
                input, target = to_cuda(input), to_cuda(target)
                output = model.forward(input["waveform"].unsqueeze(-1))
                metrics.append(eval_metrics_batched(output, target, view_dir))

            metrics = metrics_pc_gpu.average_dict_list_batched(metrics)
            logger.log_scalar_metrics(metrics, epoch, "test")

        logger.save_weights(model, "last_epoch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra_tag", type=str, help="name")
    parser.add_argument("--cfg_name", type=str, required=True, help="name")

    args = parser.parse_args()

    cfg_name = args.cfg_name
    name = f"carla_{cfg_name.split('.')[0]}_{args.extra_tag}"
    train(name, args.cfg_name)

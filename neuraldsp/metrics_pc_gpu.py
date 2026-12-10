import numpy as np
import torch
from pytorch3d.loss import chamfer_distance
from pytorch3d.loss.chamfer import _handle_pointcloud_input
from pytorch3d.ops.knn import knn_points

TOF_THRESHOLD = 10

def prepare_batched_pc(pcs):
    n_batch, n_rows, n_cols, n_patches, _ = pcs.shape
    pcs = pcs.view(n_batch, n_rows * n_cols * n_patches, 3)
    tof = torch.norm(pcs, dim=-1)

    masks = tof > 0
    pcs_without_zeros = [pc[mask] for pc, mask in zip(pcs, masks)]
    max_points = max(pc.shape[0] for pc in pcs_without_zeros)
    pcs_padded = torch.stack(
        [torch.nn.functional.pad(pc, (0, 0, 0, max_points - pc.shape[0])) for pc in pcs_without_zeros]
    )

    lengths = [pc.shape[0] for pc in pcs_without_zeros]
    lengths = torch.as_tensor(lengths, device=pcs.device).long()

    return pcs_padded, lengths


def get_chamfer_distance(gt_pc, pred_pc, w_gt=1.0, w_pred=1.0):
    gt_pc, gt_length = prepare_batched_pc(gt_pc)
    pred_pc, pred_length = prepare_batched_pc(pred_pc)

    distance_of_pred_point_to_gt = sided_distance(pred_pc, pred_length, gt_pc, gt_length)  # (B, P_pred)
    distance_of_gt_point_to_pred = sided_distance(gt_pc, gt_length, pred_pc, pred_length)  # (B, P_gt)

    chamfer_pred = torch.sum(distance_of_pred_point_to_gt, dim=-1) / (pred_length + 1e-5)
    chamfer_gt = torch.sum(distance_of_gt_point_to_pred, dim=-1) / (gt_length + 1e-5)
    return w_pred * chamfer_pred + w_gt * chamfer_gt


def get_min_distance(gt_pc, pred_pc):
    return get_chamfer_distance(gt_pc, pred_pc, w_pred=0.0, w_gt=1.0)


def sided_distance(x, x_lengths, y, y_lengths):
    x, x_lengths, _ = _handle_pointcloud_input(x, x_lengths, None)
    y, y_lengths, _ = _handle_pointcloud_input(y, y_lengths, None)

    N, P1, D = x.shape
    is_x_heterogeneous = (x_lengths != P1).any()
    x_mask = torch.arange(P1, device=x.device)[None] >= x_lengths[:, None]  # shape [N, P1]

    x_nn = knn_points(x, y, lengths1=x_lengths, lengths2=y_lengths, K=1, norm=2)

    cham_x = x_nn.dists[..., 0]  # (N, P1)

    if is_x_heterogeneous:
        cham_x[x_mask] = 0.0

    return torch.sqrt(cham_x)


def get_tp_fp_fn(gt_pc, pred_pc, tof_threshold=TOF_THRESHOLD):
    gt_pc, gt_length = prepare_batched_pc(gt_pc)  # (B, P_gt)
    pred_pc, pred_length = prepare_batched_pc(pred_pc)  # (B, P_Pred)

    distance_of_pred_point_to_gt = sided_distance(pred_pc, pred_length, gt_pc, gt_length)  # (B, P_pred)
    distance_of_gt_point_to_pred = sided_distance(gt_pc, gt_length, pred_pc, pred_length)  # (B, P_gt)

    gt_mask = torch.arange(gt_pc.shape[1], device=gt_pc.device)[None] >= gt_length[:, None]  # shape [N, P1]
    pred_mask = torch.arange(pred_pc.shape[1], device=pred_pc.device)[None] >= pred_length[:, None]  # shape [N, P1]

    tps = distance_of_pred_point_to_gt < TOF_THRESHOLD
    tps[pred_mask] = False
    tp = torch.sum(tps, dim=-1)

    fps = distance_of_pred_point_to_gt >= TOF_THRESHOLD
    fps[pred_mask] = False
    fp = torch.sum(fps, dim=-1)

    assert torch.all(tp + fp == pred_length)

    fns = distance_of_gt_point_to_pred >= TOF_THRESHOLD
    fns[gt_mask] = False
    fn = torch.sum(fns, dim=-1)

    return tp, fp, fn


def get_recall(gt_pc, pred_pc, tof_threshold=TOF_THRESHOLD):
    tp, fp, fn = get_tp_fp_fn(gt_pc, pred_pc, tof_threshold)
    recall = tp / (tp + fn + 1e-6)
    return recall


def get_precision(gt_pc, pred_pc, tof_threshold=TOF_THRESHOLD):
    tp, fp, fn = get_tp_fp_fn(gt_pc, pred_pc, tof_threshold)
    precision = tp / (tp + fp + 1e-6)
    return precision


def get_f_score(gt_pc, pred_pc, tof_threshold=TOF_THRESHOLD, eps=1e-5):
    precision = get_precision(gt_pc, pred_pc, TOF_THRESHOLD)
    recall = get_precision(gt_pc, pred_pc, TOF_THRESHOLD)  # <-- BUG
    f_score = 2 * (precision * recall) / (precision + recall + eps)
    return f_score


METRICS = {
    "recall": get_recall,
    "precision": get_precision,
    "fscore": get_f_score,
    "chamfer": get_chamfer_distance,
    "min_distance": get_min_distance,
}


def eval_metrics(gt_pc, pred_pc, metrics_fn_dict=METRICS, suffix=None):
    metrics_result_dict = {}
    for metric_name, metric_fn in metrics_fn_dict.items():
        key = f"{metric_name}_{suffix}" if suffix is not None else metric_name
        metrics_result_dict[key] = metric_fn(gt_pc, pred_pc).detach().cpu().tolist()
    return metrics_result_dict


def average_dict_list_batched(x):
    average_dict_list = {k: [] for k in x[0].keys()}
    for single_dict in x:
        for k, v in single_dict.items():
            average_dict_list[k] += v

    average_dict = {}
    for k, v in average_dict_list.items():
        v = np.asarray(v)
        v = np.mean(v)
        average_dict[k] = v
    return average_dict

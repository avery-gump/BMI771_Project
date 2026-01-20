import time
from tensorboardX import SummaryWriter
import numpy as np
import torch
import os

from neuraldsp.settings import TENSORBOARD_LOGDIR, ROOT_PATH
from neuraldsp.visu.visu_img import color_error, color_tof, color_prob
from neuraldsp.load_cfg import load_cfg


def flatten_dict(d, parent_key="", sep="/"):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, str(v)))
    return dict(items)


class Logger:
    def __init__(self, experiment_name, root_logdir=TENSORBOARD_LOGDIR):
        current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        name = f"{current_time}_{experiment_name}"

        self.log_dir = f"{root_logdir}/{name}"
        self.summary_writer = SummaryWriter(log_dir=self.log_dir)

    def log_image(self, image, step, tag):
        image = np.swapaxes(np.swapaxes(image, 0, 2), 1, 2)  # (3, H, W)
        self.summary_writer.add_image(tag, image, global_step=step)

    def log_error_map(self, error, step, tag, max_error=5):
        self.log_image(color_error(error, vmax=max_error), step, tag)

    def log_tof_map(self, tof, step, tag, max_tof=2112):
        self.log_image(color_tof(tof, vmax=max_tof), step, tag)

    def log_prob_map(self, prob, step, tag):
        self.log_image(color_prob(prob), step, tag)

    def log_scalar_metrics(self, metric_dict, step, prefix=None):
        for key, value in metric_dict.items():
            name = key if prefix is None else f"{prefix}/{key}"
            self.summary_writer.add_scalar(name, value, global_step=step)

    def save_weights(self, model, suffix=""):
        save_path = f"{self.log_dir}/state_dict{suffix}.pth"
        torch.save(model.state_dict(), save_path)
    def log_cfg(self, cfg_yaml_path):
        os.system(f"cp {cfg_yaml_path} {self.log_dir}")

    def flush(self):
        self.summary_writer.flush()

    def close(self):
        self.summary_writer.close()

    def finish(self):
        self.flush()
        self.close()

import numpy as np
from collections import defaultdict
from typing import Optional
import json


class TrainingLogger:
    """Unified training logger for WandB, TensorBoard, and console."""

    def __init__(self, project: str = 'rl-continuous-control', run_name: Optional[str] = None,
                 use_wandb: bool = False, use_tensorboard: bool = False, log_interval: int = 10):
        self.log_interval = log_interval
        self.step = 0
        self._metrics = defaultdict(list)
        self._writers = []

        if use_wandb:
            try:
                import wandb
                wandb.init(project=project, name=run_name)
                self._writers.append('wandb')
            except ImportError:
                pass

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(f'outputs/tensorboard/{run_name}')
                self._writers.append('tensorboard')
            except ImportError:
                pass

    def log(self, metrics: dict, step: Optional[int] = None):
        step = step or self.step
        for k, v in metrics.items():
            self._metrics[k].append(v)

        if step % self.log_interval == 0:
            self._flush(metrics, step)
        self.step += 1

    def _flush(self, metrics: dict, step: int):
        console_str = f"Step {step:>8d} | " + " | ".join(
            f"{k}: {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))
        )
        print(console_str)

        if 'wandb' in self._writers:
            import wandb
            wandb.log(metrics, step=step)

        if 'tensorboard' in self._writers:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._tb.add_scalar(k, v, step)

    def save_metrics(self, path: str):
        avg_metrics = {k: float(np.mean(v)) for k, v in self._metrics.items()}
        with open(path, 'w') as f:
            json.dump(avg_metrics, f, indent=2)
        return avg_metrics

    def close(self):
        if 'tensorboard' in self._writers:
            self._tb.close()
        if 'wandb' in self._writers:
            import wandb
            wandb.finish()

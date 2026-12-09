from functools import partial
from typing import Optional

import torch
from torch.optim import Optimizer

from src.model.base_model import BaseModel


class MultiOptimizer:
    def __init__(self, model: BaseModel, **optimizer_factories: partial[Optimizer]):
        self.optimizers = {
            name: factory(params=model.get_parameters(name))
            for name, factory in optimizer_factories.items()
        }

    def __getitem__(self, key: str):
        return self.optimizers[key]

    def step(self, name: str):
        self.optimizers[name].step()

    def zero_grad(self, name: Optional[str]=None):
        if name is None:
            for name in self.optimizers:
                self.optimizers[name].zero_grad(set_to_none=True)
        else:
            self.optimizers[name].zero_grad(set_to_none=True)

    def state_dict(self):
        return {
            name: opt.state_dict()
            for name, opt in self.optimizers.items()
        }

    def load_state_dict(self, state_dict):
        for name, opt in self.optimizers.items():
            opt.load_state_dict(state_dict[name])
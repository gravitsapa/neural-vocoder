from functools import partial

from torch.optim.lr_scheduler import LRScheduler

from src.optimizer.optimizer import MultiOptimizer


class MultiLRScheduler:
    def __init__(
            self, 
            optimizers: MultiOptimizer, 
            **scheduler_factories: partial[LRScheduler]
        ):
        self.schedulers = {
            name: factory(optimizer=optimizers[name])
            for name, factory in scheduler_factories.items()
        }

    def step(self, name: str | None = None):
        if name is not None:
            self.schedulers[name].step()
        else:
            for scheduler in self.schedulers.values():
                scheduler.step()

    def get_last_lr(self):
        return {
            name: scheduler.get_last_lr()
            for name, scheduler in self.schedulers.items()
        }

    def state_dict(self):
        return {
            name: scheduler.state_dict()
            for name, scheduler in self.schedulers.items()
        }

    def load_state_dict(self, state_dict):
        for name, scheduler in self.schedulers.items():
            scheduler.load_state_dict(state_dict[name])
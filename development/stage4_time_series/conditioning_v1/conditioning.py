"""Predeclared 2x2 numerical-conditioning ablation; no fitted outer statistics."""
from types import MethodType
import torch
from neuralforecast.common._scalers import TemporalNorm, std_statistics
from neuralforecast.common._base_model import BaseModel

ARMS = ['native', 'mask_fill', 'target_floor', 'mask_fill_target_floor']


class TargetFloorNorm(TemporalNorm):
    def transform(self, x, mask):
        shift, scale = std_statistics(x=x, mask=mask, dim=self.dim, eps=self.eps)
        scale = scale.clone()
        # BaseModel._normalization passes the target as channel zero.
        # Covariate statistics and scales are deliberately unchanged.
        scale[:, :, 0] = scale[:, :, 0].clamp_min(0.1)
        self.x_shift, self.x_scale = shift, scale
        return self.scaler(x, shift, scale)


def parse_with_mask(self, batch, windows):
    parts = list(BaseModel._parse_windows(self, batch, windows))
    # Zero in centered coordinates = observed historical window mean.
    # Keep genuine observed zeros unchanged; retain the original availability mask.
    parts[0] = torch.where(parts[1] > 0, parts[0], torch.zeros_like(parts[0]))
    return tuple(parts)


def configure(model, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if model.RECURRENT:
        raise ValueError('Only fixed-origin direct-horizon models are covered')
    if 'target_floor' in arm:
        model.scaler = TargetFloorNorm(scaler_type='standard', dim=model.scaler.dim, eps=model.scaler.eps)
    if 'mask_fill' in arm:
        model._parse_windows = MethodType(parse_with_mask, model)
    return model


def recipe(arm):
    return {'arm': arm, 'target_standard_deviation_floor': 0.1 if 'target_floor' in arm else None,
            'missing_inputs': 'Historical observed-window mean in centered coordinates' if 'mask_fill' in arm else 'Native zero placeholders',
            'future_target_used_for_statistics': False, 'covariate_scaling_changed': False,
            'observed_zero_mask_unchanged': True,
            'checkpoint_loading': 'Load original NeuralForecast checkpoint, then configure each model with this arm before prediction.',
            'novelty_claim': False}

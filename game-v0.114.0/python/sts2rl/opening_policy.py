"""Temperature of the train-time categorical policy on native Downfall runs."""

import math

import numpy as np
import torch

MODE_COMBAT, MODE_RUN = 0, 1


def validated_temperature(value):
    temperature = float(value)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("downfall_opening_temperature must be finite and positive")
    return temperature


def configured_temperature(cfg):
    temperature = validated_temperature(cfg.downfall_opening_temperature)
    return temperature if cfg.downfall_full_run else 1.0


def opening_rows(modes, acts):
    return (modes == MODE_RUN) & ((acts == 0) | (acts == 1))


def policy_logits(logits, opening, temperature):
    if temperature == 1.0:
        return logits
    opening = torch.as_tensor(opening, device=logits.device)
    return logits.float() / torch.where(opening, temperature, 1.0)[:, None]


class ActAudit:
    """Row-weighted sums over accepted minibatches, grouped by course and act."""

    fields = (
        "visits",
        "kl_rows",
        "kl_sum",
        "clipped",
        "entropy_sum",
        "multi",
        "multi_entropy_sum",
        "multi_not_top",
        "skipped_visits",
    )

    def __init__(self, device):
        self.total = torch.zeros(7, len(self.fields), device=device, dtype=torch.float64)
        self.group = torch.zeros_like(self.total)
        self.steps = torch.zeros(7, 2, device=device, dtype=torch.int64)

    @torch.no_grad()
    def minibatch(self, batch, log_ratio_pi, ratio, entropy, logits, clip):
        one = torch.ones_like(ratio)
        keep = batch["ppo_klw"]
        multi = batch["audit_multi"].float()
        kl = log_ratio_pi.expm1() - log_ratio_pi
        rows = torch.stack(
            (
                one,
                keep,
                kl * keep,
                ((ratio - 1).abs() > clip).float(),
                entropy,
                multi,
                multi * entropy,
                multi * (batch["ppo_a"] != logits.argmax(-1)),
                one,
            ),
            1,
        )
        self.group.index_add_(0, batch["audit_group"], rows.double())

    def finish_group(self, bad):
        present = self.group[:, 0] > 0
        self.steps[:, 0] += present
        self.steps[:, 1] += present & bad.bool()
        self.total[:, :-1] += torch.where(bad.bool(), 0.0, self.group[:, :-1])
        self.total[:, -1] += self.group[:, -1] * bad
        self.group.zero_()

    def report(self, applied, macro, forced, versions, version, temperature, groups, deferred):
        result = {}
        steps = self.steps.tolist()
        for g, totals in enumerate(self.total.tolist()):
            idx = applied[groups[applied] == g]
            if not len(idx) and not any(totals):
                continue
            name = ("run" if g < 3 else "practice") + f"_act{g % 3 + 1}" if g < 6 else "other"
            result[name] = dict(
                zip(self.fields, totals),
                rows=len(idx),
                macro=int(macro[idx].sum()),
                optimizer_groups=steps[g][0],
                skipped_groups=steps[g][1],
                deferred=int(deferred[idx].sum()),
                forced=int(forced[idx].sum()),
                lag_sum=int((version - versions[idx]).sum()),
                temperature=temperature if g in (0, 1) else 1.0,
            )
        return result


def audit_groups(data):
    acts = data.header[:, 6]
    return np.where((acts >= 0) & (acts < 3), acts + 3 * (data.modes() != MODE_RUN), 6).astype(np.int64)

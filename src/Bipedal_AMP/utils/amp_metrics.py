# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Extra TensorBoard metrics for skrl's AMP agent, which only logs the discriminator loss.

Before every update this scores a batch of the rollout's AMP observations (policy) and a fresh batch of reference
motions (expert) with the current discriminator and logs:

* ``Discriminator / accuracy policy``: share of policy transitions it calls fake (logit < 0).
* ``Discriminator / accuracy expert``: share of reference transitions it calls real (logit > 0).
* ``Discriminator / accuracy``: mean of the two. Around 0.5-0.8 is healthy; pinned near 1.0 means the
  discriminator wins outright and the style reward stops guiding the policy.
* ``Reward / Style reward (mean)``: the style reward skrl computes from those logits, -log(1 - D).
"""

from __future__ import annotations

import torch


def add_discriminator_metrics(agent, num_samples: int = 4096) -> None:
    """Wrap ``agent.update`` so each update also logs discriminator accuracy and the mean style reward."""
    original_update = agent.update

    def update(*, timestep: int, timesteps: int) -> None:
        try:
            _track(agent, num_samples)
        except Exception as err:  # metrics must never stop training
            print(f"[WARN] discriminator metrics skipped: {err}")
        return original_update(timestep=timestep, timesteps=timesteps)

    agent.update = update


@torch.no_grad()
def _track(agent, num_samples: int) -> None:
    amp = agent.memory.get_tensor_by_name("amp_observations")
    amp = amp.reshape(-1, amp.shape[-1])
    n = min(num_samples, amp.shape[0])
    idx = torch.randint(0, amp.shape[0], (n,), device=amp.device)
    policy = agent._amp_observation_preprocessor(amp[idx])
    expert = agent._amp_observation_preprocessor(agent.collect_reference_motions(n))
    policy_logits, _ = agent.discriminator.act({"observations": policy}, role="discriminator")
    expert_logits, _ = agent.discriminator.act({"observations": expert}, role="discriminator")

    acc_policy = (policy_logits < 0).float().mean().item()
    acc_expert = (expert_logits > 0).float().mean().item()
    style = -torch.log(torch.clamp(1.0 - torch.sigmoid(policy_logits), min=1e-4)).mean().item()
    agent.track_data("Discriminator / accuracy policy", acc_policy)
    agent.track_data("Discriminator / accuracy expert", acc_expert)
    agent.track_data("Discriminator / accuracy", 0.5 * (acc_policy + acc_expert))
    agent.track_data("Reward / Style reward (mean)", style)

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from common.config import CFG, Config


class ActorCriticLSTM(nn.Module):
    """Shared FC + LSTM with actor and critic heads, matching the CICA-SON spirit."""
    def __init__(self, state_dim: int, action_dim: int, cfg: Config = CFG):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.fc = nn.Linear(state_dim, cfg.hidden_dim)
        self.lstm = nn.LSTM(cfg.hidden_dim, cfg.lstm_dim, batch_first=True)
        self.actor = nn.Linear(cfg.lstm_dim, action_dim)
        self.critic = nn.Linear(cfg.lstm_dim, 1)

    def initial_state(self, batch_size: int = 1, device=None):
        device = device or next(self.parameters()).device
        h = torch.zeros(1, batch_size, self.lstm.hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.lstm.hidden_size, device=device)
        return h, c

    def forward(self, x: torch.Tensor, hidden=None):
        # x: [B, T, state_dim] or [B, state_dim]
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = torch.tanh(self.fc(x))
        if hidden is None:
            hidden = self.initial_state(batch_size=x.shape[0], device=x.device)
        out, new_hidden = self.lstm(z, hidden)
        logits = self.actor(out)
        values = self.critic(out).squeeze(-1)
        return logits, values, new_hidden

    @torch.no_grad()
    def act(
        self,
        state: np.ndarray,
        hidden=None,
        deterministic: bool = False,
        action_mask: np.ndarray | None = None,
    ):
        st = torch.as_tensor(state, dtype=torch.float32).view(1, 1, -1)
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Inference mode forbidden during specialist collection")
        with torch.enable_grad():
            logits, value, new_hidden = self.forward(st, hidden)
        logits=logits.detach();value=value.detach();new_hidden=tuple(v.detach() for v in new_hidden)
        action_logits = logits[:, -1, :]
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool).view(1, -1)
            if not bool(mask.any()):
                raise ValueError("action_mask must permit at least one action")
            action_logits = action_logits.masked_fill(~mask, -1e9)
        dist = Categorical(logits=action_logits)
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value[:, -1].item()), new_hidden, dist.probs.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def policy_probs(self, state: np.ndarray, hidden=None):
        st = torch.as_tensor(state, dtype=torch.float32).view(1, 1, -1)
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Inference mode forbidden during specialist collection")
        with torch.enable_grad():
            logits, value, new_hidden = self.forward(st, hidden)
        logits=logits.detach();value=value.detach();new_hidden=tuple(v.detach() for v in new_hidden)
        probs = torch.softmax(logits[:, -1, :], dim=-1).squeeze(0).cpu().numpy()
        return probs, new_hidden


class ActorCriticMLP(nn.Module):

    def __init__(self, state_dim, action_dim, cfg=CFG):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        self.shared = nn.Sequential(
            nn.Linear(state_dim, cfg.hidden_dim),
            nn.Tanh(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Tanh(),
        )

        self.actor = nn.Linear(cfg.hidden_dim, action_dim)
        self.critic = nn.Linear(cfg.hidden_dim, 1)

    def initial_state(self, batch_size=1, device=None):
        return None

    def forward(self, x, hidden=None):

        if x.dim() == 3:
            B, T, S = x.shape
            x = x.reshape(B * T, S)

            z = self.shared(x)

            logits = self.actor(z)
            values = self.critic(z).squeeze(-1)

            logits = logits.reshape(B, T, self.action_dim)
            values = values.reshape(B, T)

            return logits, values, None

        z = self.shared(x)

        logits = self.actor(z)
        values = self.critic(z).squeeze(-1)

        return logits, values, None

    @torch.no_grad()
    def act(self, state, hidden=None, deterministic=False, action_mask=None):

        st = torch.as_tensor(state, dtype=torch.float32).view(1, -1)

        logits, value, _ = self.forward(st)

        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool).view(1, -1)
            if not bool(mask.any()):
                raise ValueError("action_mask must permit at least one action")
            logits = logits.masked_fill(~mask, -1e9)
        dist = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()

        return (
            int(action.item()),
            float(dist.log_prob(action).item()),
            float(value.item()),
            None,
            dist.probs.squeeze(0).cpu().numpy(),
        )

    @torch.no_grad()
    def policy_probs(self, state, hidden=None):

        st = torch.as_tensor(state, dtype=torch.float32).view(1, -1)

        logits, _, _ = self.forward(st)

        probs = torch.softmax(logits, dim=-1)

        return probs.squeeze(0).cpu().numpy(), None

@dataclass
class PPOBatch:
    states: np.ndarray
    actions: np.ndarray
    logprobs: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray
    action_masks: np.ndarray | None = None
    fallback_flags: np.ndarray | None = None


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values + [0.0], dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    adv = np.zeros_like(rewards, dtype=np.float32)
    lastgaelam = 0.0
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        adv[t] = lastgaelam
    returns = adv + values[:-1]
    return returns, adv


def ppo_update(model: ActorCriticLSTM, opt, batch: PPOBatch, cfg: Config = CFG):
    """PPO update with contiguous mini-batches for recurrent rollouts.

    The rollout is a sequence of RU decisions. For LSTM stability, mini-batches are
    contiguous sequence chunks rather than arbitrary individual timesteps. Each chunk
    starts with a zero recurrent state, which is a simple truncated-BPTT compromise.
    Set cfg.minibatches=1 to recover full-batch PPO.
    """
    states_all = torch.as_tensor(batch.states, dtype=torch.float32)        # [T,S]
    actions_all = torch.as_tensor(batch.actions, dtype=torch.long)         # [T]
    old_logp_all = torch.as_tensor(batch.logprobs, dtype=torch.float32)    # [T]
    returns_all = torch.as_tensor(batch.returns, dtype=torch.float32)      # [T]
    adv_all = torch.as_tensor(batch.advantages, dtype=torch.float32)       # [T]
    masks_all = (
        None
        if batch.action_masks is None
        else torch.as_tensor(batch.action_masks, dtype=torch.bool)
    )
    adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

    nonfallback_all = (torch.ones_like(actions_all, dtype=torch.bool) if batch.fallback_flags is None else ~torch.as_tensor(batch.fallback_flags, dtype=torch.bool))
    if not torch.equal(old_logp_all[~nonfallback_all], torch.zeros_like(old_logp_all[~nonfallback_all])):
        raise ValueError("Deterministic fallback old_logp must be zero")
    n = states_all.shape[0]
    mb_count = max(int(getattr(cfg, "minibatches", 1)), 1)
    mb_size = max(int(np.ceil(n / mb_count)), 1)
    total_loss = 0.0
    total_updates = 0
    first_log_error = None
    first_ratio_error = None
    first_nonfallback_count = 0

    for epoch in range(cfg.ppo_epochs):
        # Shuffle contiguous chunks, not individual timesteps, to preserve local sequence structure.
        starts = list(range(0, n, mb_size))
        np.random.shuffle(starts)
        for start in starts:
            end = min(start + mb_size, n)
            states = states_all[start:end].unsqueeze(0)       # [1,T_mb,S]
            actions = actions_all[start:end].unsqueeze(0)     # [1,T_mb]
            old_logp = old_logp_all[start:end].unsqueeze(0)
            returns = returns_all[start:end].unsqueeze(0)
            adv = adv_all[start:end].unsqueeze(0)

            logits, values, _ = model(states)
            if masks_all is not None:
                masks = masks_all[start:end].unsqueeze(0)
                logits = logits.masked_fill(~masks, -1e9)
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(actions)
            nonfallback = nonfallback_all[start:end].unsqueeze(0)
            if epoch == 0 and start == 0:
                if not torch.isfinite(new_logp).all() or not torch.isfinite(old_logp).all():
                    raise RuntimeError("Nonfinite specialist first-update log probabilities")
                delta=(new_logp-old_logp)[nonfallback].detach()
                first_nonfallback_count = int(delta.numel())
                if delta.numel():
                    ratio_delta = delta.exp() - 1
                    if not torch.isfinite(delta).all() or not torch.isfinite(ratio_delta).all():
                        raise RuntimeError("Nonfinite specialist first-update probability errors")
                    first_log_error = float(delta.abs().max())
                    first_ratio_error = float(ratio_delta.abs().max())
                    if first_log_error > 1e-5 or first_ratio_error > 1e-5:
                        raise RuntimeError("Specialist first-update probability inconsistency")
            entropy = (dist.entropy() * nonfallback).mean()
            ratio = torch.exp(torch.where(nonfallback, new_logp, old_logp) - old_logp)
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
            policy_loss = -(torch.min(unclipped, clipped) * nonfallback).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            total_loss += float(loss.item())
            total_updates += 1
    return {"loss": total_loss / max(total_updates, 1), "ppo_updates": total_updates,
            "initial_log_error": first_log_error, "initial_ratio_error": first_ratio_error,
            "initial_probability_measurement_available": first_nonfallback_count > 0,
            "initial_nonfallback_count": first_nonfallback_count}

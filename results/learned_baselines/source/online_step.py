"""Use the PPO forward execution path online, then discard the local graph."""
import torch

def online_step(model, state, hidden):
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Inference mode is forbidden during trainable rollout collection")
    with torch.enable_grad():
        outputs = model(state, hidden)
    return tuple(
        tuple(value.detach() for value in item)
        if isinstance(item, tuple) else item.detach()
        for item in outputs
    )

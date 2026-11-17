"""Config-conditioned mixture: flat expert for 1v1/2v2, pointer expert for 1v2."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from mc_rl.entity_pointer import FlatRecurrentPointerPolicy, RecurrentEntityPointerPolicy


@dataclass
class RoutedAgent:
    flat_path: str
    pointer_path: str
    hidden: int = 128

    def __post_init__(self):
        flat_ck = torch.load(self.flat_path, map_location="cpu")
        self.flat = FlatRecurrentPointerPolicy(
            hidden=flat_ck.get("hidden", self.hidden), heads=4,
            obs_size=flat_ck.get("obs_size", 577),
            target_n=flat_ck.get("target_n", 8),
        )
        self.flat.load_state_dict(flat_ck["state_dict"]); self.flat.eval()
        ptr_ck = torch.load(self.pointer_path, map_location="cpu")
        self.pointer = RecurrentEntityPointerPolicy(hidden=ptr_ck.get("hidden", self.hidden), heads=4)
        self.pointer.load_state_dict(ptr_ck["state_dict"]); self.pointer.eval()

    @staticmethod
    def route(sizes: dict) -> str:
        # 1 A vs >=2 B is the only configuration that needs the pointer expert.
        return "pointer" if int(sizes.get("A", 2)) == 1 and int(sizes.get("B", 1)) >= 2 else "flat"

    def reset(self):
        self.hidden_state = None

    def act(self, obs, sizes: dict, max_entities: int = 7, deterministic: bool = True):
        kind = self.route(sizes)
        model = self.pointer if kind == "pointer" else self.flat
        out = model.act(
            torch.as_tensor(obs, dtype=torch.float32),
            max_entities=max_entities,
            deterministic=deterministic,
            hidden=self.hidden_state,
        )
        self.hidden_state = out[3]
        return out[0], kind

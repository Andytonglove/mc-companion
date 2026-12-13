"""Entity-token attention + pointer target head for general NvN.

This is the model-side core of the general NvN architecture in
``docs/reports/NVN_ARCHITECTURE_2026-11-12.md``.  It deliberately does not depend on a
fixed target-head size: the target is a pointer over the entity tokens, so the
same policy can score 2, 4 or N entities and mask allies/dead slots.

The current 334-d obs is flattened as:
    self(7) + K*slot(23) + team(3) + K*type(58)
``obs_to_tokens`` reconstructs the per-entity tokens.  A future env can feed
variable N directly; the encoder/pointer below already takes N as an input
dimension.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

SELF_SIZE = 7
SLOT_SIZE = 23
TEAM_SIZE = 3
TYPE_SIZE = 58
K_ENTITIES = 4
EQUIPMENT_SIZE = 12
SPECIAL_SIZE = 8
OBS_SIZE = SELF_SIZE + K_ENTITIES * SLOT_SIZE + TEAM_SIZE + K_ENTITIES * TYPE_SIZE
V2_TOKEN_SIZE = SLOT_SIZE + TYPE_SIZE + EQUIPMENT_SIZE + SPECIAL_SIZE
V2_OBS_SIZE = SELF_SIZE + 7 * V2_TOKEN_SIZE + TEAM_SIZE
SELF_EQUIP_SIZE = 4
SELF_STATE_SIZE = 12  # [has_shield, weapon, armor, attack_cd, obs_f/l/r/b, has_food, food, shield_up, recent_dmg]
V3_OBS_SIZE = V2_OBS_SIZE + SELF_EQUIP_SIZE
V4_OBS_SIZE = V2_OBS_SIZE + SELF_STATE_SIZE
SPATIAL_GRID_SIZE = 11
SPATIAL_TERRAIN_CHANNELS = 5  # [floor_solid(y-1), feet_solid(y), head_solid(y+1), ceil_solid(y+2), hazard]
SPATIAL_ENTITY_CHANNELS = 4   # [enemy_melee, enemy_ranged, enemy_creeper, ally]
SPATIAL_CHANNELS = SPATIAL_TERRAIN_CHANNELS + SPATIAL_ENTITY_CHANNELS  # 9
SPATIAL_FLAT_SIZE = SPATIAL_CHANNELS * SPATIAL_GRID_SIZE * SPATIAL_GRID_SIZE  # 1089
V5_OBS_SIZE = V4_OBS_SIZE + SPATIAL_FLAT_SIZE  # 1818
NON_TARGET_NVEC = (3, 3, 2, 2, 2, 2, 3)  # forward..use after target


@dataclass
class PointerOutput:
    target_logits: torch.Tensor       # (B, N+1), 0 = no target
    action_logits: list[torch.Tensor] # seven heads
    value: torch.Tensor               # (B, 1)
    embedding: torch.Tensor           # (B, hidden)
    entity_tokens: torch.Tensor       # (B, N, hidden)


def obs_to_tokens(obs: np.ndarray | torch.Tensor, max_entities: int = K_ENTITIES):
    """Split a flattened typed obs into (self, slot, team, type) blocks."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)
    expected = SELF_SIZE + max_entities * SLOT_SIZE + TEAM_SIZE + max_entities * TYPE_SIZE
    if x.shape[-1] != expected:
        raise ValueError(f"obs dim {x.shape[-1]} != {expected} for max_entities={max_entities}")
    p = 0
    self_vec = x[:, p:p + SELF_SIZE]; p += SELF_SIZE
    slot = x[:, p:p + max_entities * SLOT_SIZE].reshape(-1, max_entities, SLOT_SIZE); p += max_entities * SLOT_SIZE
    team = x[:, p:p + TEAM_SIZE]; p += TEAM_SIZE
    types = x[:, p:p + max_entities * TYPE_SIZE].reshape(-1, max_entities, TYPE_SIZE)
    if squeeze:
        return self_vec[0], slot[0], team[0], types[0]
    return self_vec, slot, team, types




def obs_to_tokens_v2(obs, max_entities: int = 7):
    """Split a 717-d v2 obs into self/slot/team/type/equipment/special blocks."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)
    expected = SELF_SIZE + max_entities * V2_TOKEN_SIZE + TEAM_SIZE
    if x.shape[-1] != expected:
        raise ValueError(f"obs dim {x.shape[-1]} != {expected} for v2 max_entities={max_entities}")
    p = 0
    self_vec = x[:, p:p + SELF_SIZE]; p += SELF_SIZE
    slot = x[:, p:p + max_entities * SLOT_SIZE].reshape(-1, max_entities, SLOT_SIZE); p += max_entities * SLOT_SIZE
    team = x[:, p:p + TEAM_SIZE]; p += TEAM_SIZE
    types = x[:, p:p + max_entities * TYPE_SIZE].reshape(-1, max_entities, TYPE_SIZE); p += max_entities * TYPE_SIZE
    equip = x[:, p:p + max_entities * EQUIPMENT_SIZE].reshape(-1, max_entities, EQUIPMENT_SIZE); p += max_entities * EQUIPMENT_SIZE
    special = x[:, p:p + max_entities * SPECIAL_SIZE].reshape(-1, max_entities, SPECIAL_SIZE)
    if squeeze:
        return self_vec[0], slot[0], team[0], types[0], equip[0], special[0]
    return self_vec, slot, team, types, equip, special


def obs_to_tokens_v3(obs, max_entities: int = 7, self_equip_size: int = SELF_EQUIP_SIZE):
    """Split a 721-d v3 obs into v2 blocks plus trailing self-equipment block."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)
    base_dim = SELF_SIZE + max_entities * V2_TOKEN_SIZE + TEAM_SIZE
    expected = base_dim + self_equip_size
    if x.shape[-1] != expected:
        raise ValueError(f"obs dim {x.shape[-1]} != {expected} for v3 max_entities={max_entities}")
    self_vec, slot, team, types, equip, special = obs_to_tokens_v2(x[:, :base_dim], max_entities=max_entities)
    self_equip = x[:, base_dim:expected]
    if squeeze:
        return self_vec[0], slot[0], team[0], types[0], equip[0], special[0], self_equip[0]
    return self_vec, slot, team, types, equip, special, self_equip


def masks_from_slot(slot: torch.Tensor, target_only: bool = False):
    """valid ``(B,N)`` from slot[...,0]; target mask excludes allies.

    ``slot`` may be (N, SLOT_SIZE) or (B,N,SLOT_SIZE).
    """
    single = slot.ndim == 2
    if single:
        slot = slot.unsqueeze(0)
    valid = slot[..., 0] > 0.5
    if target_only:
        valid = valid & (slot[..., 2] < 0.5)
    if single:
        return valid[0]
    return valid


def split_spatial_tail(obs, *, spatial_grid: int = 0, spatial_channels: int = SPATIAL_CHANNELS):
    """Split optional trailing ``(C * G * G)`` flattened 2.5D spatial grid from obs."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    if spatial_grid <= 0 or spatial_channels <= 0:
        return x, None
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)
    flat = int(spatial_channels) * int(spatial_grid) * int(spatial_grid)
    if x.shape[-1] <= flat:
        raise ValueError(f"obs dim {x.shape[-1]} too small for spatial tail {flat}")
    prefix = x[:, :-flat]
    grid = x[:, -flat:].reshape(-1, int(spatial_channels), int(spatial_grid), int(spatial_grid))
    if squeeze:
        return prefix[0], grid[0]
    return prefix, grid


class SpatialGridEncoder(nn.Module):
    """Lightweight 2.5D Voxel-as-Channels + entity-overlay CNN with zero-init residual output.

    Consumes ``(B, C, G, G)`` ego-centric terrain + semantic entity grids (default ``9 x 11 x 11``),
    extracts a 7x7 receptive-field representation (global max + global avg + center cell), and
    projects into ``hidden`` via a strictly zero-initialized linear layer so warm-starting from
    flat-ground checkpoints produces bit-identical step-0 logits.
    """

    def __init__(self, in_channels: int = SPATIAL_CHANNELS, grid_size: int = SPATIAL_GRID_SIZE, hidden: int = 128):
        super().__init__()
        self.in_channels = int(in_channels)
        self.grid_size = int(grid_size)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(32 * 3, hidden)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
        feat = self.conv(grid)  # (B, 32, G, G)
        g_max = feat.amax(dim=(2, 3))
        g_avg = feat.mean(dim=(2, 3))
        mid = self.grid_size // 2
        center = feat[:, :, mid, mid]
        return self.out_proj(torch.cat([g_max, g_avg, center], dim=-1))


def pool_spatial_sectors(grid: torch.Tensor, grid_size: int = SPATIAL_GRID_SIZE) -> torch.Tensor:
    """Pool 13 explicit ego-centric sectors (center, near/far 4-way, 4 near diagonals) -> (B, 13 * C)."""
    if grid.ndim == 3:
        grid = grid.unsqueeze(0)
    g = int(grid_size)
    c = g // 2
    s_center = grid[:, :, c, c]
    s_ahead_n = grid[:, :, max(0, c - 2):c, max(0, c - 1):min(g, c + 2)].amax(dim=(2, 3))
    s_behind_n = grid[:, :, c + 1:min(g, c + 3), max(0, c - 1):min(g, c + 2)].amax(dim=(2, 3))
    s_left_n = grid[:, :, max(0, c - 1):min(g, c + 2), max(0, c - 2):c].amax(dim=(2, 3))
    s_right_n = grid[:, :, max(0, c - 1):min(g, c + 2), c + 1:min(g, c + 3)].amax(dim=(2, 3))

    s_ahead_f = grid[:, :, 0:max(1, c - 2), max(0, c - 2):min(g, c + 3)].amax(dim=(2, 3))
    s_behind_f = grid[:, :, min(g - 1, c + 3):g, max(0, c - 2):min(g, c + 3)].amax(dim=(2, 3))
    s_left_f = grid[:, :, max(0, c - 2):min(g, c + 3), 0:max(1, c - 2)].amax(dim=(2, 3))
    s_right_f = grid[:, :, max(0, c - 2):min(g, c + 3), min(g - 1, c + 3):g].amax(dim=(2, 3))

    s_fl = grid[:, :, max(0, c - 2):c, max(0, c - 2):c].amax(dim=(2, 3))
    s_fr = grid[:, :, max(0, c - 2):c, c + 1:min(g, c + 3)].amax(dim=(2, 3))
    s_bl = grid[:, :, c + 1:min(g, c + 3), max(0, c - 2):c].amax(dim=(2, 3))
    s_br = grid[:, :, c + 1:min(g, c + 3), c + 1:min(g, c + 3)].amax(dim=(2, 3))

    return torch.cat([
        s_center,
        s_ahead_n, s_behind_n, s_left_n, s_right_n,
        s_ahead_f, s_behind_f, s_left_f, s_right_f,
        s_fl, s_fr, s_bl, s_br,
    ], dim=-1)


class SpatialNavSkip(nn.Module):
    """Left-right equivariant, ±2-block hazard-gated directional residual expert onto (fwd/back, strafe).

    Consumes all 9 channels (terrain + enemy melee/ranged/creeper + ally) across 13 explicit
    ego-centric sectors, averages predictions with the horizontally mirrored grid (swapping L<->R
    strafe logits) for exact geometric equivariance, and gates outputs by whether any `ch4: hazard`
    cell lies within the inner ±2-block (5x5) danger zone around the bot.
    - Outside ±2 blocks of hazard (including all flat/micro arenas): output is strictly 0.0 ->
      mathematically zero forgetting on Solo-Kite-v2 combat/kiting/eating.
    - Inside ±2 blocks of cliff/water/lava: exact mirror-symmetric steering away from hazards
      before touching the 1.55-block Safe Action Shield.
    """

    def __init__(self, in_channels: int = SPATIAL_CHANNELS, grid_size: int = SPATIAL_GRID_SIZE, hidden: int = 128):
        super().__init__()
        self.in_channels = int(in_channels)
        self.grid_size = int(grid_size)
        self.num_sectors = 13
        in_dim = self.num_sectors * self.in_channels
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 6),  # 3 (fwd/back) + 3 (strafe: none, left, right)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _sector_pool(self, grid: torch.Tensor) -> torch.Tensor:
        return pool_spatial_sectors(grid, self.grid_size)

    def forward(
        self, grid: torch.Tensor, h_act: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
        sec_orig = pool_spatial_sectors(grid, self.grid_size)
        sec_flip = pool_spatial_sectors(torch.flip(grid, dims=[-1]), self.grid_size)
        out_orig = self.net(sec_orig)
        out_flip = self.net(sec_flip)

        # Exact left-right equivariance: fwd invariant, strafe swaps left(4) <-> right(5)
        d_fwd = 0.5 * (out_orig[:, 0:3] + out_flip[:, 0:3])
        d_strf = 0.5 * (out_orig[:, 3:6] + out_flip[:, [3, 5, 4]])

        c = self.grid_size // 2
        r = min(2, c)
        haz_gate = grid[:, 4, c - r:c + r + 1, c - r:c + r + 1].amax(dim=(1, 2)).clamp(0.0, 1.0).unsqueeze(-1)
        return haz_gate * d_fwd, haz_gate * d_strf


class EntityAttentionEncoder(nn.Module):
    """Self token + entity tokens -> masked attention -> pooled embedding (+ optional 2.5D spatial CNN)."""

    def __init__(self, hidden: int = 128, heads: int = 4, dropout: float = 0.0,
                 obs_v2: bool = False, self_equip_size: int = 0,
                 spatial_grid: int = 0, spatial_channels: int = SPATIAL_CHANNELS):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.hidden = hidden
        self.obs_v2 = bool(obs_v2)
        self.self_equip_size = int(self_equip_size)
        self.spatial_grid = int(spatial_grid)
        self.spatial_channels = int(spatial_channels) if self.spatial_grid > 0 else 0
        self.self_proj = nn.Linear(SELF_SIZE, hidden)
        self.team_proj = nn.Linear(TEAM_SIZE, hidden)
        self.self_equip_proj = nn.Linear(self.self_equip_size, hidden) if self.self_equip_size > 0 else None
        if self.self_equip_proj is not None:
            nn.init.zeros_(self.self_equip_proj.weight)
            nn.init.zeros_(self.self_equip_proj.bias)
        self.spatial_encoder = (
            SpatialGridEncoder(in_channels=self.spatial_channels, grid_size=self.spatial_grid, hidden=hidden)
            if self.spatial_grid > 0 else None
        )
        input_size = SLOT_SIZE + TYPE_SIZE + (EQUIPMENT_SIZE + SPECIAL_SIZE if self.obs_v2 else 0)
        self.entity_proj = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.pool = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())

    def forward(self, self_vec, slot, team, types, entity_mask=None, equipment=None, special=None,
                self_equip=None, spatial=None):
        if self_vec.ndim == 1:
            self_vec, slot, team, types = (t.unsqueeze(0) for t in (self_vec, slot, team, types))
            if equipment is not None:
                equipment = equipment.unsqueeze(0)
            if special is not None:
                special = special.unsqueeze(0)
            if self_equip is not None:
                self_equip = self_equip.unsqueeze(0)
            if spatial is not None and spatial.ndim == 3:
                spatial = spatial.unsqueeze(0)
        b, n, _ = slot.shape
        if entity_mask is None:
            entity_mask = slot[..., 0] > 0.5
        entity_mask = entity_mask.to(torch.bool)
        if entity_mask.ndim == 1:
            entity_mask = entity_mask.unsqueeze(0)
        token_parts = [slot, types]
        if self.obs_v2:
            if equipment is None or special is None:
                raise ValueError("obs_v2 encoder needs equipment and special blocks")
            token_parts += [equipment, special]
        tokens = self.entity_proj(torch.cat(token_parts, dim=-1))
        self_token = self.self_proj(self_vec) + self.team_proj(team)
        if self.self_equip_proj is not None and self_equip is not None:
            self_token = self_token + self.self_equip_proj(self_equip)
        seq = torch.cat([self_token.unsqueeze(1), tokens], dim=1)
        # self slot is never masked; absorbed slots are.
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=seq.device), ~entity_mask], dim=1)
        attn_out, _ = self.attn(seq, seq, seq, key_padding_mask=pad, need_weights=False)
        attn_out = self.norm(attn_out + seq)
        self_out = attn_out[:, 0]
        ent_out = attn_out[:, 1:]
        w = entity_mask.to(attn_out.dtype).unsqueeze(-1)
        pooled_ent = (ent_out * w).sum(1) / w.sum(1).clamp_min(1.0)
        embedding = self.pool(self_out + pooled_ent)
        if self.spatial_encoder is not None and spatial is not None:
            embedding = embedding + self.spatial_encoder(spatial)
        return embedding, ent_out


class PointerTargetHead(nn.Module):
    """Pointer over entity tokens; index 0 is the learned "no target" logit."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.no_target = nn.Parameter(torch.zeros(1))
        self.scale = hidden ** -0.5

    def forward(self, embedding, entity_tokens, target_mask=None):
        q = self.query(embedding).unsqueeze(1)
        k = self.key(entity_tokens)
        scores = (q * k).sum(-1) * self.scale  # (B,N)
        if target_mask is not None:
            target_mask = target_mask.to(torch.bool)
            scores = scores.masked_fill(~target_mask, -1e9)
        return torch.cat([self.no_target.expand(scores.shape[0], 1), scores], dim=1)


class EntityPointerPolicy(nn.Module):
    """Attention encoder + pointer target + seven non-target action heads."""

    def __init__(self, hidden: int = 128, heads: int = 4, dropout: float = 0.0,
                 obs_v2: bool = False, identity_size: int = 0, a2_adapter: bool = False):
        super().__init__()
        self.hidden = hidden
        self.obs_v2 = bool(obs_v2)
        self.a2_adapter = None
        if a2_adapter:
            self.a2_adapter = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            nn.init.zeros_(self.a2_adapter[2].weight); nn.init.zeros_(self.a2_adapter[2].bias)
        self.identity_proj = nn.Linear(identity_size, hidden) if identity_size else None
        if self.identity_proj is not None:
            nn.init.zeros_(self.identity_proj.weight); nn.init.zeros_(self.identity_proj.bias)
        self.encoder = EntityAttentionEncoder(hidden=hidden, heads=heads, dropout=dropout, obs_v2=obs_v2)
        self.target = PointerTargetHead(hidden)
        self.action_heads = nn.ModuleList([
            nn.Linear(hidden, n) for n in NON_TARGET_NVEC
        ])
        self.critic = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, self_vec, slot, team, types, entity_mask=None, target_mask=None,
                equipment=None, special=None, identity=None) -> PointerOutput:
        if identity is not None and identity.ndim == 1:
            identity = identity.unsqueeze(0)
        emb, tokens = self.encoder(self_vec, slot, team, types, entity_mask, equipment, special)
        if self.identity_proj is not None and identity is not None:
            emb = emb + self.identity_proj(identity)
        if self.a2_adapter is not None and identity is not None:
            emb = emb + identity[:, 1:2] * self.a2_adapter(emb)
        target_logits = self.target(emb, tokens, target_mask)
        action_logits = [head(emb) for head in self.action_heads]
        return PointerOutput(target_logits, action_logits, self.critic(emb), emb, tokens)

    def forward_obs(self, obs, max_entities: int = K_ENTITIES, identity=None):
        if self.obs_v2:
            self_vec, slot, team, types, equipment, special = obs_to_tokens_v2(obs, max_entities)
        else:
            self_vec, slot, team, types = obs_to_tokens(obs, max_entities)
            equipment = special = None
        entity_mask = masks_from_slot(slot)
        target_mask = masks_from_slot(slot, target_only=True)
        return self(self_vec, slot, team, types, entity_mask, target_mask, equipment, special, identity)

    @torch.no_grad()
    def act(self, obs, max_entities: int = K_ENTITIES, deterministic: bool = False, identity=None):
        single = torch.as_tensor(obs).ndim == 1
        out = self.forward_obs(obs, max_entities, identity=identity)
        target = torch.argmax(out.target_logits, -1) if deterministic else torch.distributions.Categorical(logits=out.target_logits).sample()
        acts = [torch.argmax(l, -1) if deterministic else torch.distributions.Categorical(logits=l).sample() for l in out.action_logits]
        action = torch.stack([target] + acts, dim=-1)
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        for l, a in zip(out.action_logits, acts):
            logp = logp + torch.distributions.Categorical(logits=l).log_prob(a)
        value = out.value.squeeze(-1)
        if single:
            return action[0], logp[0], value[0]
        return action, logp, value

    def evaluate_obs_actions(self, obs, actions, max_entities: int = K_ENTITIES):
        """PPO helper: log-prob/entropy/value for a batch of 8-head actions."""
        actions = torch.as_tensor(actions, dtype=torch.long)
        if actions.ndim == 1:
            actions = actions.unsqueeze(0)
        out = self.forward_obs(obs, max_entities=max_entities)
        target = actions[:, 0]
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        entropy = torch.distributions.Categorical(logits=out.target_logits).entropy()
        for i, logits in enumerate(out.action_logits):
            dist = torch.distributions.Categorical(logits=logits)
            logp = logp + dist.log_prob(actions[:, i + 1])
            entropy = entropy + dist.entropy()
        return logp, entropy, out.value.squeeze(-1)


@dataclass
class RecurrentPointerOutput:
    target_logits: torch.Tensor
    action_logits: list[torch.Tensor]
    value: torch.Tensor
    embedding: torch.Tensor
    entity_tokens: torch.Tensor
    hidden: tuple[torch.Tensor, torch.Tensor]


class RecurrentEntityPointerPolicy(nn.Module):
    """Entity attention + pointer + LSTM temporal memory.

    Keeps the variable-N entity token encoder and pointer target head from the
    feedforward model, then adds a one-layer LSTM cell between the pooled
    embedding and the action/critic heads.  This is the pointer counterpart of
    the earlier RecurrentPPO/MlpLstmPolicy models.
    """

    def __init__(self, hidden: int = 128, heads: int = 4, dropout: float = 0.0,
                 obs_v2: bool = False, identity_size: int = 0, a2_adapter: bool = False,
                 num_roles: int = 0, self_equip_size: int = 0, role_film: bool = False,
                 spatial_grid: int = 0, spatial_channels: int = SPATIAL_CHANNELS,
                 spatial_nav_skip: bool = False):
        super().__init__()
        self.hidden = hidden
        self.obs_v2 = bool(obs_v2)
        self.num_roles = int(num_roles)
        self.self_equip_size = int(self_equip_size)
        self.role_film = bool(role_film) and self.num_roles > 0
        self.spatial_grid = int(spatial_grid)
        self.spatial_channels = int(spatial_channels) if self.spatial_grid > 0 else 0
        self.use_spatial_nav_skip = bool(spatial_nav_skip) and self.spatial_grid > 0
        self.a2_adapter = None
        if a2_adapter:
            self.a2_adapter = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            nn.init.zeros_(self.a2_adapter[2].weight); nn.init.zeros_(self.a2_adapter[2].bias)
        self.identity_proj = nn.Linear(identity_size, hidden) if identity_size else None
        if self.identity_proj is not None:
            nn.init.zeros_(self.identity_proj.weight); nn.init.zeros_(self.identity_proj.bias)
        self.role_selector = nn.Linear(hidden, self.num_roles) if self.num_roles > 0 else None
        self.role_equip_skip = (
            nn.Linear(self.self_equip_size, self.num_roles)
            if (self.role_film and self.self_equip_size > 0) else None
        )
        if self.role_equip_skip is not None:
            nn.init.normal_(self.role_equip_skip.weight, mean=0.0, std=0.25)
            nn.init.zeros_(self.role_equip_skip.bias)
        if self.num_roles > 0:
            self.role_embeddings = nn.Parameter(torch.zeros(self.num_roles, hidden))
            nn.init.normal_(self.role_embeddings, mean=0.0, std=0.1 if self.role_film else 0.02)
        else:
            self.role_embeddings = None
        if self.role_film:
            self.role_film_scale = nn.Linear(hidden, hidden)
            self.role_film_shift = nn.Linear(hidden, hidden)
            nn.init.zeros_(self.role_film_scale.weight); nn.init.zeros_(self.role_film_scale.bias)
            nn.init.zeros_(self.role_film_shift.weight); nn.init.zeros_(self.role_film_shift.bias)
        else:
            self.role_film_scale = None
            self.role_film_shift = None
        self.last_role_probs: Optional[torch.Tensor] = None
        self.encoder = EntityAttentionEncoder(
            hidden=hidden, heads=heads, dropout=dropout, obs_v2=obs_v2,
            self_equip_size=self.self_equip_size,
            spatial_grid=self.spatial_grid,
            spatial_channels=self.spatial_channels if self.spatial_grid > 0 else SPATIAL_CHANNELS,
        )
        self.rnn = nn.LSTMCell(hidden, hidden)
        self.target = PointerTargetHead(hidden)
        self.action_heads = nn.ModuleList([nn.Linear(hidden, n) for n in NON_TARGET_NVEC])
        self.spatial_nav_skip = (
            SpatialNavSkip(in_channels=self.spatial_channels, grid_size=self.spatial_grid, hidden=hidden)
            if self.use_spatial_nav_skip else None
        )
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def zero_hidden(self, batch: int = 1, device=None):
        device = device or next(self.parameters()).device
        return (torch.zeros(batch, self.hidden, device=device),
                torch.zeros(batch, self.hidden, device=device))

    def forward(self, self_vec, slot, team, types, entity_mask=None, target_mask=None, hidden=None,
                equipment=None, special=None, identity=None, self_equip=None, spatial=None):
        if identity is not None and identity.ndim == 1:
            identity = identity.unsqueeze(0)
        if self_vec.ndim == 1:
            self_vec, slot, team, types = (t.unsqueeze(0) for t in (self_vec, slot, team, types))
            if equipment is not None:
                equipment = equipment.unsqueeze(0)
            if special is not None:
                special = special.unsqueeze(0)
            if self_equip is not None:
                self_equip = self_equip.unsqueeze(0)
            if spatial is not None and spatial.ndim == 3:
                spatial = spatial.unsqueeze(0)
        b = slot.shape[0]
        if hidden is None:
            hidden = self.zero_hidden(b, slot.device)
        emb, tokens = self.encoder(
            self_vec, slot, team, types, entity_mask, equipment, special,
            self_equip=self_equip, spatial=spatial,
        )
        if self.identity_proj is not None and identity is not None:
            emb = emb + self.identity_proj(identity)
        if self.a2_adapter is not None and identity is not None:
            emb = emb + identity[:, 1:2] * self.a2_adapter(emb)
        role_ctx = None
        if self.role_selector is not None and self.role_embeddings is not None:
            role_logits = self.role_selector(emb)
            if self.role_equip_skip is not None and self_equip is not None:
                role_logits = role_logits + self.role_equip_skip(self_equip)
            role_probs = torch.softmax(role_logits, dim=-1)
            self.last_role_probs = role_probs
            role_ctx = role_probs @ self.role_embeddings
            emb = emb + role_ctx
        else:
            self.last_role_probs = None
        h, c = self.rnn(emb, hidden)
        hidden = (h, c)
        h_act = h
        if role_ctx is not None and self.role_film_scale is not None and self.role_film_shift is not None:
            h_act = h * (1.0 + self.role_film_scale(role_ctx)) + self.role_film_shift(role_ctx)
        target_logits = self.target(h_act, tokens, target_mask)
        action_logits = [head(h_act) for head in self.action_heads]
        if self.spatial_nav_skip is not None and spatial is not None:
            d_fwd, d_strf = self.spatial_nav_skip(spatial, h_act)
            action_logits[0] = action_logits[0] + d_fwd
            action_logits[1] = action_logits[1] + d_strf
        # Mask out invalid shield=1 when self_equip[0] (has_shield) is 0.
        if self.self_equip_size > 0 and self_equip is not None:
            no_shield = (self_equip[:, 0] < 0.5).unsqueeze(-1)
            shield_mask = torch.cat([torch.zeros_like(no_shield), no_shield], dim=-1)
            action_logits[3] = action_logits[3].masked_fill(shield_mask, -1e4)
            # Mask out invalid use=1/2 when physically unable to eat (has_food == 0 or food_level >= 0.98).
            if self.self_equip_size >= 10:
                cannot_eat = ((self_equip[:, 8] < 0.5) | (self_equip[:, 9] >= 0.98)).unsqueeze(-1)
                use_mask = torch.cat([torch.zeros_like(cannot_eat), cannot_eat, cannot_eat], dim=-1)
                action_logits[6] = action_logits[6].masked_fill(use_mask, -1e4)
        return RecurrentPointerOutput(target_logits, action_logits, self.critic(h_act), h_act, tokens, hidden)

    def role_probs_from_obs(self, obs, max_entities: int = K_ENTITIES) -> Optional[torch.Tensor]:
        """Compute differentiable latent-role probabilities directly from an obs batch."""
        if self.role_selector is None:
            return None
        base_obs, spatial = split_spatial_tail(
            obs, spatial_grid=self.spatial_grid, spatial_channels=self.spatial_channels,
        )
        self_equip = None
        if self.obs_v2 and self.self_equip_size > 0:
            self_vec, slot, team, types, equipment, special, self_equip = obs_to_tokens_v3(
                base_obs, max_entities, self_equip_size=self.self_equip_size,
            )
        elif self.obs_v2:
            self_vec, slot, team, types, equipment, special = obs_to_tokens_v2(base_obs, max_entities)
        else:
            self_vec, slot, team, types = obs_to_tokens(base_obs, max_entities)
            equipment = special = None
        emb, _ = self.encoder(
            self_vec, slot, team, types, masks_from_slot(slot), equipment, special,
            self_equip=self_equip, spatial=spatial,
        )
        role_logits = self.role_selector(emb)
        if self.role_equip_skip is not None and self_equip is not None:
            role_logits = role_logits + self.role_equip_skip(self_equip)
        return torch.softmax(role_logits, dim=-1)

    def forward_obs(self, obs, max_entities: int = K_ENTITIES, hidden=None, identity=None):
        base_obs, spatial = split_spatial_tail(
            obs, spatial_grid=self.spatial_grid, spatial_channels=self.spatial_channels,
        )
        self_equip = None
        if self.obs_v2 and self.self_equip_size > 0:
            self_vec, slot, team, types, equipment, special, self_equip = obs_to_tokens_v3(
                base_obs, max_entities, self_equip_size=self.self_equip_size,
            )
        elif self.obs_v2:
            self_vec, slot, team, types, equipment, special = obs_to_tokens_v2(base_obs, max_entities)
        else:
            self_vec, slot, team, types = obs_to_tokens(base_obs, max_entities)
            equipment = special = None
        entity_mask = masks_from_slot(slot)
        target_mask = masks_from_slot(slot, target_only=True)
        return self(
            self_vec, slot, team, types, entity_mask, target_mask, hidden,
            equipment, special, identity, self_equip=self_equip, spatial=spatial,
        )

    @torch.no_grad()
    def act(self, obs, max_entities: int = K_ENTITIES, deterministic: bool = False, hidden=None, identity=None):
        single = torch.as_tensor(obs).ndim == 1
        out = self.forward_obs(obs, max_entities, hidden, identity=identity)
        target = torch.argmax(out.target_logits, -1) if deterministic else torch.distributions.Categorical(logits=out.target_logits).sample()
        acts = [torch.argmax(l, -1) if deterministic else torch.distributions.Categorical(logits=l).sample() for l in out.action_logits]
        action = torch.stack([target] + acts, dim=-1)
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        for l, a in zip(out.action_logits, acts):
            logp = logp + torch.distributions.Categorical(logits=l).log_prob(a)
        value = out.value.squeeze(-1)
        hidden = out.hidden
        if single:
            return action[0], logp[0], value[0], (hidden[0][0:1].detach(), hidden[1][0:1].detach())
        return action, logp, value, (hidden[0].detach(), hidden[1].detach())

    def evaluate_obs_actions(self, obs, actions, max_entities: int = K_ENTITIES, hidden=None):
        actions = torch.as_tensor(actions, dtype=torch.long)
        if actions.ndim == 1:
            actions = actions.unsqueeze(0)
        out = self.forward_obs(obs, max_entities, hidden)
        target = actions[:, 0]
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        entropy = torch.distributions.Categorical(logits=out.target_logits).entropy()
        for i, logits in enumerate(out.action_logits):
            dist = torch.distributions.Categorical(logits=logits)
            logp = logp + dist.log_prob(actions[:, i + 1])
            entropy = entropy + dist.entropy()
        return logp, entropy, out.value.squeeze(-1), out.hidden


class FlatRecurrentPointerPolicy(nn.Module):
    """Control model: flattened 334 obs -> MLP -> LSTM -> 5-way target + 7 heads.

    This is the 63%-style architecture, exposed with the same act/evaluate
    interface as the entity-pointer policies so the same custom BC/PPO code can
    train it.  It exists to isolate "custom training" from "attention/pointer".
    """

    def __init__(self, hidden: int = 128, heads: int = 4, obs_size: int = 334, target_n: int = 5):
        super().__init__()
        self.hidden = hidden
        self.obs_size = obs_size
        self.target_n = target_n
        self.mlp = nn.Sequential(
            nn.Linear(obs_size, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.rnn = nn.LSTMCell(hidden, hidden)
        self.target = nn.Linear(hidden, self.target_n)
        self.action_heads = nn.ModuleList([nn.Linear(hidden, n) for n in NON_TARGET_NVEC])
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def zero_hidden(self, batch: int = 1, device=None):
        device = device or next(self.parameters()).device
        return (torch.zeros(batch, self.hidden, device=device),
                torch.zeros(batch, self.hidden, device=device))

    def forward_obs(self, obs, max_entities: int = K_ENTITIES, hidden=None, identity=None):
        x = torch.as_tensor(obs, dtype=torch.float32)
        single = x.ndim == 1
        if single:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.obs_size:
            raise ValueError(f"flat policy expects {self.obs_size}, got {x.shape[-1]}")
        if hidden is None:
            hidden = self.zero_hidden(x.shape[0], x.device)
        emb = self.mlp(x)
        h, c = self.rnn(emb, hidden)
        hidden = (h, c)
        target_logits = self.target(h)
        action_logits = [head(h) for head in self.action_heads]
        tokens = torch.zeros(x.shape[0], 0, self.hidden, device=x.device)
        # reuse RecurrentPointerOutput shape contract
        return RecurrentPointerOutput(target_logits, action_logits, self.critic(h), h, tokens, hidden)

    @torch.no_grad()
    def act(self, obs, max_entities: int = K_ENTITIES, deterministic: bool = False, hidden=None, identity=None):
        single = torch.as_tensor(obs).ndim == 1
        out = self.forward_obs(obs, max_entities, hidden, identity=identity)
        target = torch.argmax(out.target_logits, -1) if deterministic else torch.distributions.Categorical(logits=out.target_logits).sample()
        acts = [torch.argmax(l, -1) if deterministic else torch.distributions.Categorical(logits=l).sample() for l in out.action_logits]
        action = torch.stack([target] + acts, dim=-1)
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        for l, a in zip(out.action_logits, acts):
            logp = logp + torch.distributions.Categorical(logits=l).log_prob(a)
        value = out.value.squeeze(-1)
        hidden = out.hidden
        if single:
            return action[0], logp[0], value[0], (hidden[0][0:1].detach(), hidden[1][0:1].detach())
        return action, logp, value, (hidden[0].detach(), hidden[1].detach())

    def evaluate_obs_actions(self, obs, actions, max_entities: int = K_ENTITIES, hidden=None):
        actions = torch.as_tensor(actions, dtype=torch.long)
        if actions.ndim == 1:
            actions = actions.unsqueeze(0)
        out = self.forward_obs(obs, max_entities, hidden)
        target = actions[:, 0]
        logp = torch.distributions.Categorical(logits=out.target_logits).log_prob(target)
        entropy = torch.distributions.Categorical(logits=out.target_logits).entropy()
        for i, logits in enumerate(out.action_logits):
            dist = torch.distributions.Categorical(logits=logits)
            logp = logp + dist.log_prob(actions[:, i + 1])
            entropy = entropy + dist.entropy()
        return logp, entropy, out.value.squeeze(-1), out.hidden

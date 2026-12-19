"""Run a real RMUC 2027 V8 2.5D CAD match and export a self-contained interactive HTML replay.

Visualizes the full V8 realistic rule set with zero external CDN dependencies:
  - Embedded base64 PNG of the real 2.5D CAD elevation & obstacle map (via PIL build_arena_bg)
  - Tunnels, 3-step heavy stairs (HEAVY_STAIRS_BOUNDS), heavy lob spots (B1-B3 / R1-R3)
  - Outposts (HP + full-control shield), bases (HP + gold bloom halo), fortresses (hex + 10s arc + defender)
  - Small & large power runes (channeling progress, tokens, active buff rings)
  - Sentry 6.5m range ring, dashed goal_xy_m waypoint, color-coded hit rays (incl. thick orange 42mm lob)
  - All 8 robots with HP bars & posture rings
  - V8 Economy & Assembly panel, Objectives/Fortress/Runes/Control panel, 8-Unit HP grid,
    Semantic Queue panel (active/next/done/waiting), and clickable milestone event jump list.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image
import torch

torch.set_num_threads(1)

from rmuc2027_sim.deploy_adapter import (
    OBS_DIM as BASE_OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    ActorCritic,
    HybridSemanticActorCritic,
    SentryPolicyAdapter,
)
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    _assembly_core_point,
    _heavy_lob_spots,
    _objective_physical_center,
    _resource_station_point,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.map_25d import ArenaMap25D, CENTRAL_STAIRS_BOUNDS, HEAVY_STAIRS_BOUNDS, ONE_STEP_STAIRS_BOUNDS, TUNNEL_BOUNDS
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent
from rmuc2027_sim.semantic_queue import PRESET_TACTIC_NAMES, build_preset_queue

NUM_ACTIONS = len(TacticalAction)
MAP_W = 1120
MAP_H = 600  # Exact 28:15 CAD aspect ratio

DEFAULT_MODEL_PATH = ROOT / "outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt"
DEFAULT_OUT_PATH = ROOT / "outputs/v8_realistic_main/replay/RMUC2027_V8_replay.html"

FROZEN_OPPONENT_CKPTS: Dict[str, Tuple[Path, str]] = {
    "v2_seedA": (ROOT / "outputs/v2_seedA_2027/best_model.pt", "V2 种子A 冻结冠军"),
    "v2_seedB": (ROOT / "outputs/v2_seedB_4227/best_model.pt", "V2 种子B 冻结冠军"),
    "v3_best": (ROOT / "outputs/v3_league_main/best_model.pt", "V3 冻结冠军"),
    "v4_best": (ROOT / "outputs/v4_league_main/best_model.pt", "V4 冻结冠军"),
    "v5_best": (ROOT / "outputs/v5_league_main/best_model.pt", "V5 冻结冠军"),
    "v6_best": (ROOT / "outputs/v6_semantic_main/best_model.pt", "V6 语义冠军"),
    "v7_best": (ROOT / "outputs/v7_semantic_main/best_model.pt", "V7 语义冠军"),
    "v8_best": (ROOT / "outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt", "V8 真实物理冠军"),
}

ROBOT_ORDER: Tuple[str, ...] = (
    "blue_sentry",
    "red_sentry",
    "blue_hero_engineer",
    "red_hero_engineer",
    "blue_standard",
    "red_standard",
    "blue_standard_2",
    "red_standard_2",
)

ROBOT_ZH: Dict[str, str] = {
    "blue_sentry": "蓝哨兵",
    "red_sentry": "红哨兵",
    "blue_hero_engineer": "蓝重装",
    "red_hero_engineer": "红重装",
    "blue_standard": "蓝1号步兵",
    "red_standard": "红1号步兵",
    "blue_standard_2": "蓝2号步兵",
    "red_standard_2": "红2号步兵",
}

TACTIC_ZH: Dict[str, str] = {
    "push": "推进抢点",
    "engage": "积极交战",
    "support": "支援掩护",
    "hold": "守点卡位",
    "patrol": "常规巡逻",
    "retreat": "撤退补给",
    "regroup": "重整待命",
}

PRIORITY_ZH: Dict[str, str] = {
    "central_buff": "中央高地",
    "outpost": "前哨站",
    "base": "基地",
    "robots": "敌方单位",
    "heavy_disrupt": "干扰重装",
}

AGGRESSION_ZH: Dict[str, str] = {
    "defensive": "保守",
    "balanced": "均衡",
    "aggressive": "激进",
}

ACTION_ZH: Dict[str, str] = {
    "INIT": "开局初始化",
    "CONTEST_CENTRAL_BUFF": "争夺中央高地",
    "ESCORT_MINING_ROUTE": "护航重装采矿",
    "HARASS_ENEMY_MINER": "骚扰敌方重装",
    "HOLD_TUNNEL_CHOKE": "卡位狗洞咽喉",
    "SUPPORT_ALLY": "支援友军步兵",
    "RETREAT_TO_SUPPLY": "撤退补给回血",
    "DEFEND_OUTPOST": "防守前哨站",
    "DEFEND_BASE": "回防基地",
    "SWITCH_POSTURE_ATTACK": "切换进攻姿态",
    "SWITCH_POSTURE_DEFENSE": "切换防御姿态",
    "SWITCH_POSTURE_MOVE": "切换移动姿态",
}

PRESET_ZH: Dict[str, str] = {
    "central_control": "稳健控图流",
    "rush_outpost": "强拆前哨流",
    "defend_counter": "防守反击流",
    "anti_heavy": "针对重装流",
    "blitz_base": "暴力炸鱼流",
}


def build_arena_bg(arena: ArenaMap25D, map_w: int, map_h: int) -> Image.Image:
    """Render physically faithful 2.5D CAD elevation & true obstacle base image (no inflated nav_blocked blobs)."""
    h_grid = arena.height_m  # (rows, cols), row 0 is y_min
    raw_obs = getattr(arena, "occupancy_raw", arena.nav_blocked)
    rows, cols = h_grid.shape

    rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
    # Navigable terrain shaded by elevation (dark slate -> teal highland)
    elev_norm = np.clip(h_grid / 1.0, 0.0, 1.0)
    rgb[..., 0] = (24 + elev_norm * 36).astype(np.uint8)
    rgb[..., 1] = (34 + elev_norm * 68).astype(np.uint8)
    rgb[..., 2] = (46 + elev_norm * 78).astype(np.uint8)

    # Low CAD bevels/curbs (<0.45m) rendered subtly as terrace edges; tall walls/pillars (>=0.45m) as solid CAD structures
    low_edge = raw_obs & (h_grid < 0.45)
    tall_obs = raw_obs & (h_grid >= 0.45)
    rgb[low_edge, 0] = np.clip(rgb[low_edge, 0].astype(np.int32) + 14, 0, 255).astype(np.uint8)
    rgb[low_edge, 1] = np.clip(rgb[low_edge, 1].astype(np.int32) + 18, 0, 255).astype(np.uint8)
    rgb[low_edge, 2] = np.clip(rgb[low_edge, 2].astype(np.int32) + 22, 0, 255).astype(np.uint8)

    obs_norm = np.clip((h_grid - 0.45) / 1.8, 0.0, 1.0)
    rgb[tall_obs, 0] = (62 + obs_norm[tall_obs] * 48).astype(np.uint8)
    rgb[tall_obs, 1] = (70 + obs_norm[tall_obs] * 44).astype(np.uint8)
    rgb[tall_obs, 2] = (82 + obs_norm[tall_obs] * 40).astype(np.uint8)

    # Flip vertically so y_max is at the top of the image
    img = Image.fromarray(np.flipud(rgb), mode="RGB").resize((map_w, map_h), Image.Resampling.BILINEAR)
    return img


def encode_arena_bg_data_uri(arena: Any, map_w: int = MAP_W, map_h: int = MAP_H) -> str:
    """Encode the 2.5D CAD arena map as an embedded base64 PNG data URI."""
    if isinstance(arena, ArenaMap25D):
        img = build_arena_bg(arena, map_w, map_h)
    else:
        img = Image.new("RGB", (map_w, map_h), (24, 34, 46))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decide_outcome(env: RMUC2027SentryEnv) -> int:
    """Exact RMUC 2027 §5.8 outcome: +1 Blue win, -1 Red win, 0 exact draw."""
    if getattr(env.config, "enable_sentry_respawn", False):
        oc, _, _ = env.official_match_outcome()
        return oc
    b_a = env.robots["blue_sentry"].alive
    r_a = env.robots["red_sentry"].alive
    if b_a != r_a:
        return 1 if b_a else -1
    if (env.blue_base_hp <= 0.0) != (env.red_base_hp <= 0.0):
        return 1 if env.red_base_hp <= 0.0 else -1
    b_tot = float(env.blue_control_score + env.blue_mining_score)
    r_tot = float(env.red_control_score + env.red_mining_score)
    if b_tot > r_tot:
        return 1
    if r_tot > b_tot:
        return -1
    if env.blue_base_hp != env.red_base_hp:
        return 1 if env.blue_base_hp > env.red_base_hp else -1
    return 0


def _match_won_blue(env: RMUC2027SentryEnv) -> bool:
    """Boolean convenience wrapper over `_decide_outcome`."""
    return _decide_outcome(env) > 0


def _describe_winner(env: RMUC2027SentryEnv) -> Dict[str, Any]:
    """Return structured RMUC 2027 §5.8 match outcome matching `_decide_outcome`."""
    sentry_respawn = bool(getattr(env.config, "enable_sentry_respawn", False))
    if sentry_respawn:
        outcome, tier, reason = env.official_match_outcome()
        blue_won = outcome > 0
        b_tot = float(env.blue_control_score)
        r_tot = float(env.red_control_score)
    else:
        outcome = _decide_outcome(env)
        blue_won = outcome > 0
        b_a = bool(env.robots["blue_sentry"].alive)
        r_a = bool(env.robots["red_sentry"].alive)
        b_base_dead = env.blue_base_hp <= 0.0
        r_base_dead = env.red_base_hp <= 0.0
        b_tot = float(env.blue_control_score + env.blue_mining_score)
        r_tot = float(env.red_control_score + env.red_mining_score)

        if b_a != r_a:
            tier = "T1·哨兵存活"
            reason = "蓝方哨兵存活（红方哨兵阵亡）" if blue_won else "红方哨兵存活（蓝方哨兵阵亡）"
        elif b_base_dead != r_base_dead:
            tier = "T2·基地摧毁"
            reason = "红方基地被摧毁" if blue_won else "蓝方基地被摧毁"
        elif b_tot != r_tot:
            tier = "T3·控图+采矿总分"
            reason = f"蓝 {b_tot:.1f} vs 红 {r_tot:.1f}"
        else:
            tier = "T3·基地剩余血量"
            reason = f"蓝基地 {env.blue_base_hp:.0f} vs 红基地 {env.red_base_hp:.0f}"

    if outcome > 0:
        winner_team, winner_label = "blue", "蓝方胜利"
    elif outcome < 0:
        winner_team, winner_label = "red", "红方胜利"
    else:
        winner_team, winner_label = "draw", "双方平局"

    return {
        "outcome": outcome,
        "blue_won": blue_won,
        "winner_team": winner_team,
        "winner_label": winner_label,
        "tier": tier,
        "reason": reason,
        "blue_total": round(b_tot, 1),
        "red_total": round(r_tot, 1),
    }


def _resolve_existing_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    alt = ROOT / raw
    if alt.exists():
        return alt
    return p


def _clear_arena_nav_caches(env: RMUC2027SentryEnv) -> None:
    """Clear A* / sentry path caches on both `env.arena` and `env._heavy_nav_arena` for exact episode isolation."""
    for nav_arena in (env.arena, getattr(env, "_heavy_nav_arena", None)):
        if nav_arena is not None and hasattr(nav_arena, "__dict__"):
            for key in ("_sentry_path_cache", "_rmuc_astar_bucket_cache"):
                cached = nav_arena.__dict__.get(key)
                if isinstance(cached, dict):
                    cached.clear()
                elif key in nav_arena.__dict__:
                    del nav_arena.__dict__[key]


def _make_checkpoint_opponent(path: Path) -> Tuple[Callable[[Dict[str, Any]], Any], bool]:
    """Load any deterministic `.ts.pt` or `.pt` (99-dim or 131-dim hybrid) checkpoint as red opponent."""
    if not path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {path}")

    # 1) Try TorchScript first
    try:
        ts_mod = torch.jit.load(str(path), map_location="cpu")
        ts_mod.eval()
        in_dim: Optional[int] = None
        is_hybrid = False
        with torch.inference_mode():
            for cand_dim in (SEMANTIC_POLICY_OBS_DIM, BASE_OBS_DIM):
                try:
                    probe = ts_mod(torch.zeros((1, cand_dim), dtype=torch.float32))
                    if isinstance(probe, torch.Tensor):
                        in_dim = cand_dim
                        is_hybrid = int(probe.shape[-1]) == NUM_ACTIONS + 2
                        break
                except Exception:
                    continue
        if in_dim is None:
            raise ValueError(f"Could not infer TorchScript input dim for {path}")

        @torch.inference_mode()
        def _ts_policy(state: Dict[str, Any]) -> Any:
            obs = np.asarray(state["enemy_obs"][:in_dim], dtype=np.float32)
            out = ts_mod(torch.from_numpy(obs).unsqueeze(0))
            if is_hybrid:
                logits = out[:, :NUM_ACTIONS]
                act_id = int(torch.argmax(logits, dim=-1).item())
                dx_n = float(torch.clamp(out[0, NUM_ACTIONS], -1.0, 1.0).item())
                dy_n = float(torch.clamp(out[0, NUM_ACTIONS + 1], -1.0, 1.0).item())
                return act_id, dx_n, dy_n
            return int(torch.argmax(out, dim=-1).item())

        return _ts_policy, bool(is_hybrid or in_dim == SEMANTIC_POLICY_OBS_DIM)
    except Exception:
        pass

    # 2) Standard PyTorch checkpoint / state_dict
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(sd, dict) or "net.0.weight" not in sd:
        raise ValueError(f"Unsupported opponent checkpoint format: {path}")

    hidden = int(sd["net.0.weight"].shape[0])
    in_dim = int(sd["net.0.weight"].shape[1])
    if "goal_head.weight" in sd and "posture_head.weight" in sd:
        from rmuc2027_sim.deploy_adapter import (
            DecoupledSemanticActorCritic,
            V11_POLICY_OBS_DIM,
            V12PreHealActorCritic,
            V12_POLICY_OBS_DIM,
        )
        if "heal_head.weight" in sd or in_dim == V12_POLICY_OBS_DIM:
            net_v12 = V12PreHealActorCritic(obs_dim=in_dim, hidden=hidden)
            net_v12.load_state_dict(sd)
            net_v12.eval()

            _prev_opp_goal: List[Optional[int]] = [None]

            @torch.inference_mode()
            def _v12_policy(state: Dict[str, Any]) -> Tuple[int, int, float, float, float]:
                from rmuc2027_sim.env import apply_goal_logit_hysteresis
                obs = np.asarray(state["enemy_obs_v12"], dtype=np.float32)
                gl, pl, om, hl, _ = net_v12(torch.from_numpy(obs).unsqueeze(0))
                g_id = apply_goal_logit_hysteresis(gl[0].cpu().numpy(), _prev_opp_goal[0], margin=0.30)
                _prev_opp_goal[0] = g_id
                return (
                    g_id,
                    int(torch.argmax(pl, dim=-1).item()),
                    float(torch.clamp(om[0, 0], -1.0, 1.0).item()),
                    float(torch.clamp(om[0, 1], -1.0, 1.0).item()),
                    1.0 if float(hl[0].item()) > 0.0 else 0.0,
                )

            return _v12_policy, True
        net_dec = DecoupledSemanticActorCritic(obs_dim=in_dim, hidden=hidden)
        net_dec.load_state_dict(sd)
        net_dec.eval()
        obs_key = "enemy_obs_v11" if in_dim == V11_POLICY_OBS_DIM else "enemy_obs_v10"

        @torch.inference_mode()
        def _decoupled_policy(state: Dict[str, Any]) -> Tuple[int, int, float, float]:
            obs = np.asarray(state[obs_key], dtype=np.float32)
            gl, pl, om, _ = net_dec(torch.from_numpy(obs).unsqueeze(0))
            return (
                int(torch.argmax(gl, dim=-1).item()),
                int(torch.argmax(pl, dim=-1).item()),
                float(torch.clamp(om[0, 0], -1.0, 1.0).item()),
                float(torch.clamp(om[0, 1], -1.0, 1.0).item()),
            )

        return _decoupled_policy, True
    if "offset_head.weight" in sd:
        net_h = HybridSemanticActorCritic(obs_dim=in_dim, act_dim=NUM_ACTIONS, hidden=hidden)
        net_h.load_state_dict(sd)
        net_h.eval()

        @torch.inference_mode()
        def _hybrid_policy(state: Dict[str, Any]) -> Tuple[int, float, float]:
            obs = np.asarray(state["enemy_obs"][:in_dim], dtype=np.float32)
            logits, off_mean, _ = net_h(torch.from_numpy(obs).unsqueeze(0))
            act_id = int(torch.argmax(logits, dim=-1).item())
            dx_n = float(torch.clamp(off_mean[0, 0], -1.0, 1.0).item())
            dy_n = float(torch.clamp(off_mean[0, 1], -1.0, 1.0).item())
            return act_id, dx_n, dy_n

        return _hybrid_policy, True

    net_d = ActorCritic(obs_dim=in_dim, act_dim=NUM_ACTIONS, hidden=hidden)
    net_d.load_state_dict(sd)
    net_d.eval()

    @torch.inference_mode()
    def _discrete_policy(state: Dict[str, Any]) -> int:
        obs = np.asarray(state["enemy_obs"][:in_dim], dtype=np.float32)
        logits, _ = net_d(torch.from_numpy(obs).unsqueeze(0))
        return int(torch.argmax(logits, dim=-1).item())

    return _discrete_policy, False


def build_opponent(spec: str, opp_label_override: Optional[str]) -> Tuple[Callable[[Dict[str, Any]], Any], str, bool]:
    """Resolve scripted style, frozen league name (`v2_seedA`..`v7_best`), or `.pt`/`.ts.pt` checkpoint."""
    if spec in OPPONENT_STYLES:
        return make_opponent(spec), opp_label_override or f"脚本 ({spec})", False
    if spec in FROZEN_OPPONENT_CKPTS:
        ckpt_path, default_lbl = FROZEN_OPPONENT_CKPTS[spec]
        fn, is_hyb = _make_checkpoint_opponent(ckpt_path)
        return fn, opp_label_override or default_lbl, is_hyb
    path = _resolve_existing_path(spec)
    if path.exists():
        fn, is_hyb = _make_checkpoint_opponent(path)
        return fn, opp_label_override or path.name, is_hyb
    raise ValueError(
        f"Unknown opponent '{spec}'. Expected one of {OPPONENT_STYLES}, "
        f"{tuple(FROZEN_OPPONENT_CKPTS.keys())}, or an existing .pt/.ts.pt path."
    )


def _format_phase_short(phase: HeroEngineerPhase) -> str:
    if phase == HeroEngineerPhase.MINING:
        return "MINING"
    if phase == HeroEngineerPhase.MOUNTING_BARREL:
        return "MOUNTING"
    return "COMBAT"


def run_v8_replay(
    *,
    model_path: Path,
    opponent_spec: str,
    opp_label_override: Optional[str],
    preset: str,
    comms_mode: str,
    seed: int,
    max_steps: int,
    title: Optional[str],
    v9_realistic: bool = False,
    v10_imca: bool = False,
    v11_tactical: bool = False,
    v12_preheal: bool = False,
    v13_aligned: bool = False,
    v13_1_openings: bool = False,
) -> Dict[str, Any]:
    """Run one deterministic V8/V9/V10/V11/V12/V13/V13.1 realistic episode and collect all replay telemetry."""
    if v13_1_openings:
        v13_aligned = True
    if v13_aligned:
        v12_preheal = True
    if v12_preheal:
        v11_tactical = True
    if v11_tactical:
        v10_imca = True
    if v10_imca:
        v9_realistic = True
    if comms_mode == "on":
        comms_prob = 1.0
    elif comms_mode == "off":
        comms_prob = 0.0
    else:
        comms_prob = 0.80

    opp_fn, opp_label, opp_is_hybrid = build_opponent(opponent_spec, opp_label_override)
    if v13_1_openings:
        cfg = MatchConfig.v13_1_imca_openings(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    elif v13_aligned:
        cfg = MatchConfig.v13_imca_aligned(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    elif v12_preheal:
        cfg = MatchConfig.v12_imca_preheal(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    elif v11_tactical:
        cfg = MatchConfig.v11_imca_tactical(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    elif v10_imca:
        cfg = MatchConfig.v10_imca_selfplay(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    elif v9_realistic:
        cfg = MatchConfig.v9_realistic(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    else:
        cfg = MatchConfig.v8_realistic(
            domain_randomization=False,
            radar_comms_probability=comms_prob,
        )
    raw_arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=raw_arena, config=cfg, opponent_policy=opp_fn, seed=seed)
    adapter = SentryPolicyAdapter(
        model_path,
        team="blue",
        arena=env.arena,
        config=cfg,
        obs_dim=None if v10_imca else SEMANTIC_POLICY_OBS_DIM,
    )

    # Exact V8 episode isolation before reset()
    _clear_arena_nav_caches(env)
    env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
    if opp_is_hybrid:
        env.set_semantic_queue("red", build_preset_queue(preset, team="red"))

    # Per-decision-step buffers populated by lightweight _physics_substep hook
    step_hits_acc: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    step_events_acc: List[Dict[str, Any]] = []

    orig_substep = env._physics_substep

    def _record_hit(
        src_key: str,
        dst_key: str,
        team_tag: str,
        p_from: Tuple[float, float],
        p_to: Tuple[float, float],
        dmg: float,
    ) -> None:
        key = (src_key, dst_key, team_tag)
        prev = step_hits_acc.get(key)
        if prev is None:
            step_hits_acc[key] = {
                "from": [round(float(p_from[0]), 2), round(float(p_from[1]), 2)],
                "to": [round(float(p_to[0]), 2), round(float(p_to[1]), 2)],
                "team": team_tag,
                "dmg": round(float(dmg), 1),
            }
        else:
            prev["from"] = [round(float(p_from[0]), 2), round(float(p_from[1]), 2)]
            prev["to"] = [round(float(p_to[0]), 2), round(float(p_to[1]), 2)]
            prev["dmg"] = round(float(prev["dmg"]) + float(dmg), 1)

    def wrapped_substep(dt: float) -> None:
        pre_hp = {rid: float(r.hp) for rid, r in env.robots.items()}
        pre_alive = {rid: bool(r.alive) for rid, r in env.robots.items()}
        pre_dart_n = len(env.dart_events)
        pre_outpost_b, pre_outpost_r = float(env.blue_outpost_hp), float(env.red_outpost_hp)
        pre_base_b, pre_base_r = float(env.blue_base_hp), float(env.red_base_hp)
        pre_rune_b, pre_rune_r = bool(env.rune_activated["blue"]), bool(env.rune_activated["red"])
        pre_lrune_b = float(env.large_rune_buff_remaining_s["blue"]) > 0.0
        pre_lrune_r = float(env.large_rune_buff_remaining_s["red"]) > 0.0
        pre_open_b, pre_open_r = bool(env.base_armor_open["blue"]), bool(env.base_armor_open["red"])
        pre_asm = {
            "blue": int(env.robots["blue_hero_engineer"].assembly_level),
            "red": int(env.robots["red_hero_engineer"].assembly_level),
        }
        pre_phase = {
            "blue": env.robots["blue_hero_engineer"].phase,
            "red": env.robots["red_hero_engineer"].phase,
        }
        pre_can_lob = {
            t: env.can_heavy_lob_enemy_base(env.robots[f"{t}_hero_engineer"])
            for t in ("blue", "red")
        }
        pre_he_cd = {
            t: float(env.robots[f"{t}_hero_engineer"].fire_cooldown_s)
            for t in ("blue", "red")
        }

        orig_substep(dt)
        t_now = round(float(env.match_time_s), 2)

        # 1) Authoritative combat & dart hit events emitted directly by RMUC2027SentryEnv
        for ev in getattr(env, "last_substep_hit_events", ()):
            kind = str(ev.get("kind", "robot"))
            ray_team = kind if kind in ("lob", "outpost", "base", "dart") else str(ev.get("team", "blue"))
            _record_hit(
                str(ev.get("shooter_id", "")),
                str(ev.get("target_id", "")),
                ray_team,
                ev["from"],
                ev["to"],
                float(ev.get("dmg", 0.0)),
            )

        # 2) Outpost & Base destruction milestones
        for target_team, pre_ohp, cur_ohp in (
            ("blue", pre_outpost_b, float(env.blue_outpost_hp)),
            ("red", pre_outpost_r, float(env.red_outpost_hp)),
        ):
            if pre_ohp > 0.0 and cur_ohp <= 0.0:
                t_zh = "蓝方" if target_team == "blue" else "红方"
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "outpost_down",
                        "team": "red" if target_team == "blue" else "blue",
                        "label": f"{t_zh}前哨站被摧毁",
                        "detail": "前哨站血量归零，基地护盾解除风险上升",
                    }
                )

        for target_team, pre_bhp, cur_bhp in (
            ("blue", pre_base_b, float(env.blue_base_hp)),
            ("red", pre_base_r, float(env.red_base_hp)),
        ):
            if pre_bhp > 0.0 and cur_bhp <= 0.0:
                t_zh = "蓝方" if target_team == "blue" else "红方"
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "base_down",
                        "team": "red" if target_team == "blue" else "blue",
                        "label": f"{t_zh}基地被摧毁！",
                        "detail": "基地血量归零",
                    }
                )

        # 3) Robot kills & respawns
        for rid, r in env.robots.items():
            if pre_alive[rid] and not r.alive:
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "kill",
                        "team": "red" if r.team == "blue" else "blue",
                        "label": f"{ROBOT_ZH.get(rid, rid)} 阵亡",
                        "detail": f"坐标 ({r.x:.1f}, {r.y:.1f})m",
                    }
                )
            if (not pre_alive[rid]) and r.alive:
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "respawn",
                        "team": r.team,
                        "label": f"{ROBOT_ZH.get(rid, rid)} 复活",
                        "detail": "读条完成（虚弱状态返补给清除，获临时无敌）",
                    }
                )

        # 4) Heavy assembly level up & combat phase unlock
        for team, t_zh in (("blue", "蓝方"), ("red", "红方")):
            he = env.robots[f"{team}_hero_engineer"]
            if int(he.assembly_level) > pre_asm[team]:
                lvl = int(he.assembly_level)
                rate = float(env.team_assembly_gold_per_10s[team])
                dbuff = float(env.team_assembly_def_buff[team]) * 100.0
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "heavy_level_up",
                        "team": team,
                        "label": f"{t_zh}重装装配升至 L{lvl}",
                        "detail": f"被动 +{rate:.0f}G/10s · 全队防御 +{dbuff:.0f}%",
                    }
                )
            if pre_phase[team] != HeroEngineerPhase.COMBAT and he.phase == HeroEngineerPhase.COMBAT:
                lob_on = bool(env.team_heavy_lob_enabled.get(team, False))
                lob_idx = int(env.team_heavy_lob_spot_idx.get(team, 0)) + 1
                prefix = "B" if team == "blue" else "R"
                mode_str = f"吊射点 {prefix}{lob_idx}" if lob_on else "前线推进"
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "heavy_combat",
                        "team": team,
                        "label": f"{t_zh}重装进入战斗阶段 (42mm)",
                        "detail": f"L{he.assembly_level} · {mode_str} · 弹药 {he.ammo}",
                    }
                )

        # 5) Small & Large Power Runes
        for team, pre_r, cur_r, t_zh in (
            ("blue", pre_rune_b, bool(env.rune_activated["blue"]), "蓝方"),
            ("red", pre_rune_r, bool(env.rune_activated["red"]), "红方"),
        ):
            if not pre_r and cur_r:
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "small_rune",
                        "team": team,
                        "label": f"{t_zh}激活小能量机关",
                        "detail": "+25% 防御增益 (45s)",
                    }
                )
        for team, pre_lr, cur_lr, t_zh in (
            ("blue", pre_lrune_b, float(env.large_rune_buff_remaining_s["blue"]) > 0.0, "蓝方"),
            ("red", pre_lrune_r, float(env.large_rune_buff_remaining_s["red"]) > 0.0, "红方"),
        ):
            if not pre_lr and cur_lr:
                atk = float(env.large_rune_atk_mult[team]) * 100.0
                df = float(env.large_rune_def_buff[team]) * 100.0
                cl = float(env.large_rune_cool_mult[team])
                rem = float(env.large_rune_buff_remaining_s[team])
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "large_rune",
                        "team": team,
                        "label": f"{t_zh}激活大能量机关",
                        "detail": f"{atk:.0f}%攻 · +{df:.0f}%防 · {cl:.0f}×冷却 ({rem:.0f}s)",
                    }
                )

        # 6) Base Armor Open ("基地开花")
        for team, pre_op, cur_op, t_zh in (
            ("blue", pre_open_b, bool(env.base_armor_open["blue"]), "蓝方"),
            ("red", pre_open_r, bool(env.base_armor_open["red"]), "红方"),
        ):
            if not pre_op and cur_op:
                atk_zh = "红方" if team == "blue" else "蓝方"
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "base_bloom",
                        "team": "red" if team == "blue" else "blue",
                        "label": f"{t_zh}基地开花！",
                        "detail": f"{atk_zh}占领{t_zh}堡垒满 10s，基地护甲完全展开",
                    }
                )

        # 7) V9 Dart hits & operator blindness
        if len(env.dart_events) > pre_dart_n:
            for dev in env.dart_events[pre_dart_n:]:
                victim = str(dev.get("victim", "blue"))
                shooter = str(dev.get("shooter", "red" if victim == "blue" else "blue"))
                v_zh = "蓝方" if victim == "blue" else "红方"
                tkind = str(dev.get("target_kind", "unknown"))
                blind_s = float(dev.get("blind_s", 0.0))
                shock = float(dev.get("hp_shock_ratio", 0.0))
                shock_txt = f" · 全队-{shock * 100:.0f}%血震荡" if shock > 0.0 else ""
                step_events_acc.append(
                    {
                        "t": t_now,
                        "kind": "dart_hit",
                        "team": shooter,
                        "label": f"⚡ 飞镖命中：{v_zh}致盲 {blind_s:.0f}s",
                        "detail": f"目标 {tkind} · 第{int(dev.get('hit_idx', 1))}发命中{shock_txt}",
                    }
                )

    env._physics_substep = wrapped_substep  # type: ignore[method-assign]

    obs, info = env.reset(seed=seed)
    frames: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    aligned_cnt = 0
    total_cnt = 0
    last_item = info.get("semantic_item_id")

    def capture_frame(
        act_name: str,
        offset: Tuple[float, float],
        aligned: bool,
        hits: List[Dict[str, Any]],
    ) -> int:
        snap = env.get_semantic_queue_snapshot("blue") or {}
        act_idx = int(snap.get("index", 0))
        q_items = []
        for idx_i, it in enumerate(snap.get("items", [])):
            raw_state = str(it.get("state", "waiting"))
            ui_state = "next" if (raw_state == "waiting" and idx_i == act_idx + 1) else raw_state
            tc = it.get("tactical_context", {})
            q_items.append(
                {
                    "id": str(it.get("item_id", "")),
                    "tactic": str(tc.get("tactic", "")),
                    "priority": str(tc.get("priority", "")),
                    "aggression": str(tc.get("aggression", "")),
                    "state": ui_state,
                }
            )

        robots_dict: Dict[str, Any] = {}
        for rid in ROBOT_ORDER:
            r = env.robots.get(rid)
            if r is None:
                continue
            entry: Dict[str, Any] = {
                "x": round(float(r.x), 3),
                "y": round(float(r.y), 3),
                "z": round(float(r.z), 2),
                "hp": round(float(r.hp), 1),
                "mhp": round(float(r.max_hp), 1),
                "alive": bool(r.alive),
                "ammo": int(r.ammo),
                "mammo": int(r.max_ammo),
                "prem": int(r.pending_remote_ammo),
                "weak": bool(r.weakened),
                "resp_p": (
                    round(min(1.0, float(r.respawn_progress_s) / max(1.0, float(r.respawn_required_s))), 3)
                    if (not r.alive and r.respawn_required_s > 0.0)
                    else 0.0
                ),
                "invuln": bool(env._is_robot_invulnerable(r)),
                "spin": bool(getattr(r, "is_spinning", False)),
                "ldef": round(float(r.terrain_leap_def_buff), 2) if r.terrain_leap_def_remaining_s > 0.0 else 0.0,
                "lcool": round(float(r.terrain_leap_cool_mult), 2) if r.terrain_leap_cool_remaining_s > 0.0 else 1.0,
            }
            if r.role == "sentry":
                entry["posture"] = r.posture.name
                entry["heat"] = round(float(r.heat), 1)
                entry["mheat"] = round(float(r.max_heat), 1)
                entry["locked"] = r.locked_target_id
            elif r.role == "hero_engineer":
                entry["lvl"] = int(r.assembly_level)
                entry["phase"] = _format_phase_short(r.phase)
                entry["leg"] = str(getattr(r, "mining_shuttle_leg", ""))
                entry["aprog"] = round(float(r.assembly_progress_s), 1)
            else:
                entry["lvl"] = int(getattr(r, "level", 1))
            robots_dict[rid] = entry

        frame_obj: Dict[str, Any] = {
            "t": round(float(env.match_time_s), 2),
            "act": act_name,
            "off": [round(float(offset[0]), 2), round(float(offset[1]), 2)],
            "goal": [round(float(c), 2) for c in env.robots["blue_sentry"].target_xy],
            "aligned": bool(aligned),
            "cmd_acc": round(aligned_cnt / max(1, total_cnt), 4),
            "viol": int(env.restricted_zone_violations),
            "comms": bool(env.team_has_radar_comms.get("blue", True)),
            "q": {
                "gen": int(snap.get("generation", 0)),
                "status": str(snap.get("status", "unknown")),
                "cur_id": snap.get("current_item_id"),
                "items": q_items,
            },
            "score": {
                "bc": round(float(env.blue_control_score), 1),
                "rc": round(float(env.red_control_score), 1),
                "bm": round(float(env.blue_mining_score), 1),
                "rm": round(float(env.red_mining_score), 1),
                "cb": int(env.central_buff_owner),
            },
            "obj": {
                "bo": round(float(env.blue_outpost_hp), 1),
                "ro": round(float(env.red_outpost_hp), 1),
                "bo_own": str(env.position_owner.get("blue_outpost_pos") or "blue"),
                "ro_own": str(env.position_owner.get("red_outpost_pos") or "red"),
                "bb": round(float(env.blue_base_hp), 1),
                "rb": round(float(env.red_base_hp), 1),
                "bo_fc": bool(env.position_full_control.get("blue_outpost_pos", False)),
                "ro_fc": bool(env.position_full_control.get("red_outpost_pos", False)),
                "bb_open": bool(env.base_armor_open.get("blue", False)),
                "rb_open": bool(env.base_armor_open.get("red", False)),
            },
            "fort": {
                "b_prog": round(float(env.fortress_attack_progress_s.get("blue", 0.0)), 2),
                "r_prog": round(float(env.fortress_attack_progress_s.get("red", 0.0)), 2),
                "b_def": env.fortress_defender_id.get("blue"),
                "r_def": env.fortress_defender_id.get("red"),
                "b_res": int(env.fortress_reserve_ammo.get("blue", 0)),
                "r_res": int(env.fortress_reserve_ammo.get("red", 0)),
            },
            "rune": {
                "b_sp": round(float(env.rune_channel_progress_s.get("blue", 0.0)), 2),
                "r_sp": round(float(env.rune_channel_progress_s.get("red", 0.0)), 2),
                "b_sa": bool(env.rune_activated.get("blue", False)),
                "r_sa": bool(env.rune_activated.get("red", False)),
                "b_sr": round(float(env.rune_buff_remaining_s.get("blue", 0.0)), 1),
                "r_sr": round(float(env.rune_buff_remaining_s.get("red", 0.0)), 1),
                "b_lt": int(env.large_rune_tokens.get("blue", 0)),
                "r_lt": int(env.large_rune_tokens.get("red", 0)),
                "b_lp": round(float(env.large_rune_channel_progress_s.get("blue", 0.0)), 2),
                "r_lp": round(float(env.large_rune_channel_progress_s.get("red", 0.0)), 2),
                "b_lr": round(float(env.large_rune_buff_remaining_s.get("blue", 0.0)), 1),
                "r_lr": round(float(env.large_rune_buff_remaining_s.get("red", 0.0)), 1),
                "b_latk": round(float(env.large_rune_atk_mult.get("blue", 1.0)), 2),
                "r_latk": round(float(env.large_rune_atk_mult.get("red", 1.0)), 2),
                "b_ldef": round(float(env.large_rune_def_buff.get("blue", 0.0)), 2),
                "r_ldef": round(float(env.large_rune_def_buff.get("red", 0.0)), 2),
                "b_lcl": round(float(env.large_rune_cool_mult.get("blue", 1.0)), 1),
                "r_lcl": round(float(env.large_rune_cool_mult.get("red", 1.0)), 1),
            },
            "econ": {
                "b_g": round(float(env.team_gold.get("blue", 0.0)), 1),
                "r_g": round(float(env.team_gold.get("red", 0.0)), 1),
                "b_ge": round(float(env.team_gold_earned.get("blue", 0.0)), 1),
                "r_ge": round(float(env.team_gold_earned.get("red", 0.0)), 1),
                "b_p10": round(float(env.team_assembly_gold_per_10s.get("blue", 0.0)), 1),
                "r_p10": round(float(env.team_assembly_gold_per_10s.get("red", 0.0)), 1),
                "b_def": round(float(env.team_assembly_def_buff.get("blue", 0.0)), 3),
                "r_def": round(float(env.team_assembly_def_buff.get("red", 0.0)), 3),
                "b_17": int(env.team_17mm_bought.get("blue", 0)),
                "r_17": int(env.team_17mm_bought.get("red", 0)),
                "b_42": int(env.team_42mm_bought.get("blue", 0)),
                "r_42": int(env.team_42mm_bought.get("red", 0)),
                "b_lidx": int(env.team_heavy_lob_spot_idx.get("blue", 0)),
                "r_lidx": int(env.team_heavy_lob_spot_idx.get("red", 0)),
            },
            "dart": {
                "b_blind": round(float(env.team_dart_blind_remaining_s.get("blue", 0.0)), 2),
                "r_blind": round(float(env.team_dart_blind_remaining_s.get("red", 0.0)), 2),
                "b_hits": int(env.team_dart_hits_taken.get("blue", 0)),
                "r_hits": int(env.team_dart_hits_taken.get("red", 0)),
            },
            "robots": robots_dict,
            "hits": hits,
        }
        frames.append(frame_obj)
        return len(frames) - 1

    # Frame 0 (init)
    capture_frame("INIT", (0.0, 0.0), True, [])
    events.append(
        {
            "frame": 0,
            "t": 0.0,
            "kind": "queue_switch",
            "team": "blue",
            "label": f"开局任务 · {last_item or 'default'}",
            "detail": f"战术包: {PRESET_ZH.get(preset, preset)} ({preset})",
        }
    )

    ended = False
    prev_v12_goal: Optional[int] = None
    for _ in range(max_steps):
        step_hits_acc.clear()
        step_events_acc.clear()

        if getattr(adapter, "is_v12_preheal", False):
            act_id, posture_id, (dx_n, dy_n), h_req = adapter.predict_v12_action(
                obs, prev_goal=prev_v12_goal, goal_hysteresis_margin=0.30
            )
            prev_v12_goal = act_id
            obs, _, term, trunc, info = env.step((act_id, posture_id, dx_n, dy_n, 1.0 if h_req else 0.0))
        elif adapter.is_decoupled_v10:
            act_id, posture_id, (dx_n, dy_n) = adapter.predict_v10_action(obs)
            obs, _, term, trunc, info = env.step((act_id, posture_id, dx_n, dy_n))
        else:
            act_id, (dx_n, dy_n) = adapter.predict_action_and_offset(obs)
            obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))

        total_cnt += 1
        aligned = bool(info.get("semantic_aligned", False))
        aligned_cnt += int(aligned)

        frame_idx = capture_frame(
            TacticalAction(act_id).name,
            (dx_n, dy_n),
            aligned,
            list(step_hits_acc.values()),
        )

        # Attach substep milestone events to this frame
        for ev in step_events_acc:
            events.append({"frame": frame_idx, **ev})

        # Queue switch milestone
        cur_item = info.get("semantic_item_id")
        if cur_item != last_item:
            ctx = info.get("semantic_context") or {}
            zh = f"{TACTIC_ZH.get(ctx.get('tactic', ''), ctx.get('tactic', ''))} / {PRIORITY_ZH.get(ctx.get('priority', ''), ctx.get('priority', ''))} / {AGGRESSION_ZH.get(ctx.get('aggression', ''), ctx.get('aggression', ''))}"
            events.append(
                {
                    "frame": frame_idx,
                    "t": round(float(env.match_time_s), 2),
                    "kind": "queue_switch",
                    "team": "blue",
                    "label": f"队列切换 → {cur_item or 'fallback'}",
                    "detail": zh,
                }
            )
            last_item = cur_item

        if term or trunc:
            ended = True
            win_info = _describe_winner(env)
            events.append(
                {
                    "frame": frame_idx,
                    "t": round(float(env.match_time_s), 2),
                    "kind": "match_end",
                    "team": win_info["winner_team"],
                    "label": f"终局 · {win_info['winner_label']} ({win_info['tier']})",
                    "detail": win_info["reason"],
                }
            )
            break

    win_info = _describe_winner(env)
    if not ended:
        events.append(
            {
                "frame": len(frames) - 1,
                "t": round(float(env.match_time_s), 2),
                "kind": "match_end",
                "team": win_info["winner_team"],
                "label": f"截断终局 · {win_info['winner_label']} ({win_info['tier']})",
                "detail": f"达到步数上限 {max_steps} · {win_info['reason']}",
            }
        )

    arena = env.arena
    bounds = [
        float(getattr(arena, "x_min", 0.0)),
        float(getattr(arena, "x_max", 28.0)),
        float(getattr(arena, "y_min", 0.0)),
        float(getattr(arena, "y_max", 15.0)),
    ]
    static_geo = {
        "bounds": bounds,
        "map_w": MAP_W,
        "map_h": MAP_H,
        "tunnels": [[round(float(v), 3) for v in box] for box in TUNNEL_BOUNDS],
        "stairs": [[round(float(v), 3) for v in box] for box in HEAVY_STAIRS_BOUNDS],
        "central_stairs": [[round(float(v), 3) for v in box] for box in CENTRAL_STAIRS_BOUNDS],
        "one_step_stairs": [[round(float(v), 3) for v in box] for box in ONE_STEP_STAIRS_BOUNDS],
        "lob_spots": {
            "blue": [[round(float(x), 3), round(float(y), 3)] for x, y in _heavy_lob_spots(arena, "blue")],
            "red": [[round(float(x), 3), round(float(y), 3)] for x, y in _heavy_lob_spots(arena, "red")],
        },
        "lob_enabled": {
            "blue": bool(env.team_heavy_lob_enabled.get("blue", False)),
            "red": bool(env.team_heavy_lob_enabled.get("red", False)),
        },
        "lob_idx": {
            "blue": int(env.team_heavy_lob_spot_idx.get("blue", 0)),
            "red": int(env.team_heavy_lob_spot_idx.get("red", 0)),
        },
        "outpost": {
            "blue": [round(float(v), 3) for v in _objective_physical_center(arena, "outpost", "blue")],
            "red": [round(float(v), 3) for v in _objective_physical_center(arena, "outpost", "red")],
        },
        "base": {
            "blue": [round(float(v), 3) for v in _objective_physical_center(arena, "base", "blue")],
            "red": [round(float(v), 3) for v in _objective_physical_center(arena, "base", "red")],
        },
        "fortress": {
            "blue": [round(float(v), 3) for v in env.landmarks["blue"]["fortress"]],
            "red": [round(float(v), 3) for v in env.landmarks["red"]["fortress"]],
        },
        "central_buff": [round(float(v), 3) for v in env.landmarks["blue"]["central_buff"]],
        "rune": {
            "blue": [round(float(v), 3) for v in env._opening_rune_point("blue")],
            "red": [round(float(v), 3) for v in env._opening_rune_point("red")],
        },
        "assembly_zones": {
            "enabled": bool(cfg.enable_assembly_restricted_zone),
            "radius_m": round(float(cfg.restricted_assembly_radius_m), 3),
            "blue": [round(float(v), 3) for v in _assembly_core_point(arena, "blue")],
            "red": [round(float(v), 3) for v in _assembly_core_point(arena, "red")],
        },
        "resource_stations": {
            "blue": [round(float(v), 3) for v in _resource_station_point(arena, "blue")],
            "red": [round(float(v), 3) for v in _resource_station_point(arena, "red")],
        },
        "workbenches": {
            "blue": [round(float(v), 3) for v in _semantic_anchor(arena, "workbench", "blue")],
            "red": [round(float(v), 3) for v in _semantic_anchor(arena, "workbench", "red")],
        },
        "caps": {
            "outpost_hp": float(cfg.outpost_max_hp),
            "base_hp": float(cfg.base_max_hp),
            "ammo_17": int(cfg.ammo_17mm_team_buy_cap),
            "ammo_42": int(cfg.ammo_42mm_team_buy_cap),
            "fort_unlock_s": float(cfg.fortress_attack_unlock_s),
            "fort_capture_s": float(cfg.fortress_attack_capture_s),
            "small_rune_s": float(cfg.opening_rune_channel_s),
            "large_rune_s": float(cfg.large_rune_channel_s),
            "decision_dt": float(cfg.decision_dt),
        },
    }

    default_title = (
        "RMUC 2027 V9 拟人全规则 · 复活/飞镖致盲/R57装配禁区/效用AI · 交互式赛场回放"
        if v9_realistic
        else "RMUC 2027 V8 真实物理与经济系统 · 交互式赛场回放"
    )
    return {
        "title": title or default_title,
        "v9_realistic": bool(v9_realistic),
        "archetypes": {
            "blue": str(env.team_npc_archetype.get("blue", "legacy_script")),
            "red": str(env.team_npc_archetype.get("red", "legacy_script")),
        },
        "model_name": model_path.name,
        "opponent_spec": opponent_spec,
        "opponent_label": opp_label,
        "preset": preset,
        "preset_zh": PRESET_ZH.get(preset, preset),
        "comms_mode": comms_mode,
        "comms_active": bool(env.team_has_radar_comms.get("blue", True)),
        "seed": int(seed),
        "duration_s": round(float(env.match_time_s), 2),
        "cmd_acc": round(aligned_cnt / max(1, total_cnt), 4),
        "violations": int(env.restricted_zone_violations),
        "winner": win_info,
        "bg_png": encode_arena_bg_data_uri(arena, MAP_W, MAP_H),
        "geo": static_geo,
        "events": events,
        "frames": frames,
        "zh": {
            "tactic": TACTIC_ZH,
            "priority": PRIORITY_ZH,
            "aggression": AGGRESSION_ZH,
            "action": ACTION_ZH,
            "robot": ROBOT_ZH,
        },
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__PAGE_TITLE__</title>
<style>
:root{
  --bg:#0b1118;--panel:#131c26;--card:#0e151e;--line:#253344;--line2:#334860;
  --text:#eaf2fa;--muted:#8ca2b8;--mint:#4ee6b8;--blue:#4ea8ff;--red:#ff6b6b;
  --gold:#ffd166;--orange:#ff8c2b;--purple:#c084fc;
}
*{box-sizing:border-box}
body{margin:0;padding:16px 20px 28px;background:var(--bg);color:var(--text);font:13.5px/1.5 system-ui,-apple-system,Segoe UI,Roboto,"Noto Sans CJK SC",sans-serif}
.wrap{max-width:1620px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;padding:14px 18px;background:var(--panel);border:1px solid var(--line);border-radius:14px}
.kicker{font:700 11px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.06em;color:var(--mint);text-transform:uppercase}
h1{font-size:20px;margin:4px 0 4px;line-height:1.25}
h2{font-size:14px;margin:0;color:#d6e4f2;font-weight:700;letter-spacing:.01em}
small,.muted{color:var(--muted)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.header-right{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.clock-box{text-align:right}
.clock{font:700 28px/1 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--mint)}
.winner-banner{padding:8px 14px;border-radius:11px;border:1px solid;display:flex;flex-direction:column;gap:1px;min-width:190px}
.winner-banner.blue{background:rgba(78,168,255,.14);border-color:rgba(78,168,255,.6);color:#b9dfff}
.winner-banner.red{background:rgba(255,107,107,.14);border-color:rgba(255,107,107,.6);color:#ffc1c1}
.winner-banner b{font-size:14px}
.winner-banner small{color:inherit;opacity:.88;font-size:11.5px}

.ctrl-bar{margin-top:12px;padding:12px 16px;background:var(--panel);border:1px solid var(--line);border-radius:14px}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.btn-group{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button,select{font:inherit;border:1px solid var(--line2);padding:6px 12px;background:#1c2938;color:var(--text);border-radius:8px;cursor:pointer;transition:.12s border-color,.12s background}
button:hover,select:hover{border-color:var(--mint);background:#223244}
#play{background:var(--mint);color:#082119;border-color:var(--mint);font-weight:700;min-width:92px}
#play:hover{background:#6ef0c8}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line2);background:#182330}
.pill.ok{color:var(--mint);border-color:rgba(78,230,184,.45);background:rgba(78,230,184,.1)}
.pill.warn{color:var(--gold);border-color:rgba(255,209,102,.45);background:rgba(255,209,102,.1)}
.pill.bad{color:var(--red);border-color:rgba(255,107,107,.5);background:rgba(255,107,107,.12)}
.pill.blue{color:#8cc8ff;border-color:rgba(78,168,255,.45);background:rgba(78,168,255,.12)}
.pill.red{color:#ff9c9c;border-color:rgba(255,107,107,.45);background:rgba(255,107,107,.12)}
.pill.purple{color:#d8b4fe;border-color:rgba(192,132,252,.45);background:rgba(192,132,252,.12)}
.pill.dart{color:#ffe076;border-color:rgba(251,191,36,.75);background:rgba(245,158,11,.22)}

.scrub-wrap{position:relative;margin-top:10px;padding-bottom:8px}
input[type=range]{width:100%;accent-color:var(--mint);cursor:pointer;margin:0}
.ticks{position:relative;height:7px;margin-top:2px;background:#0d141c;border-radius:4px;overflow:hidden}
.tick{position:absolute;top:0;bottom:0;width:3px;border-radius:2px;transform:translateX(-1px);opacity:.9}

.main-grid{display:grid;grid-template-columns:minmax(680px,1.42fr) minmax(420px,1fr);gap:14px;margin-top:14px;align-items:start}
@media (max-width:1180px){.main-grid{grid-template-columns:1fr}}
.col{display:flex;flex-direction:column;gap:14px}
section{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.sec-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;flex-wrap:wrap}

canvas{width:100%;height:auto;background:#0a1017;border:1px solid var(--line2);border-radius:10px;display:block}
.action-strip{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-top:9px;padding:8px 11px;background:var(--card);border:1px solid var(--line);border-radius:9px;font-size:12.5px}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin-top:8px;font-size:11.5px;color:var(--muted)}
.lg{display:inline-flex;align-items:center;gap:5px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.line-sw{width:16px;height:3px;display:inline-block;border-radius:2px}

.econ-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.team-card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:11px 12px}
.team-card.blue{border-top:2px solid var(--blue)}
.team-card.red{border-top:2px solid var(--red)}
.kv-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:7px 10px;margin-top:8px}
.kv{background:#121b26;border:1px solid #1e2c3b;border-radius:7px;padding:6px 8px}
.kv small{display:block;font-size:11px;color:var(--muted)}
.kv b{font-size:14px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.asm-bar{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-top:6px}
.asm-seg{height:7px;border-radius:3px;background:#1d2a38}
.asm-seg.on-b{background:var(--blue)}
.asm-seg.on-r{background:var(--red)}

.score-bar-wrap{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px}
.dual-bar{display:flex;height:10px;border-radius:6px;overflow:hidden;background:#1a2532;margin:7px 0}
.dual-b{background:linear-gradient(90deg,#2d7dd2,#4ea8ff)}
.dual-r{background:linear-gradient(90deg,#ff6b6b,#d94848)}
.obj-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.mini-card{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.bar-bg{height:6px;background:#1d2a38;border-radius:4px;overflow:hidden;margin-top:5px}
.bar-fg{height:100%;border-radius:4px;transition:width .08s linear}
.bar-b{background:var(--blue)}.bar-r{background:var(--red)}.bar-g{background:var(--gold)}.bar-m{background:var(--mint)}.bar-p{background:var(--purple)}.bar-c{background:#38bdf8}

.unit-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.unit-card{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.unit-card.dead{opacity:.48}
.unit-top{display:flex;align-items:center;justify-content:space-between;gap:6px}
.unit-meta{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:4px;font-size:11.5px;color:var(--muted)}
.tag{display:inline-block;padding:1px 6px;border-radius:5px;font-size:11px;font-weight:600;background:#1b2836;border:1px solid #2b3d52}
.tag.atk{color:#ff9b73;border-color:rgba(255,140,43,.5)}
.tag.def{color:#6ee7d8;border-color:rgba(78,230,184,.5)}
.tag.mov{color:#b7cbe0}
.tag.combat{color:var(--orange);border-color:rgba(255,140,43,.5)}
.tag.mount{color:var(--gold);border-color:rgba(255,209,102,.5)}
.tag.mine{color:#8cc8ff}
.tag.weak{color:#94a3b8;border-color:rgba(148,163,184,.5);background:rgba(100,116,139,.18)}
.tag.invuln{color:#f8fafc;border-color:rgba(248,250,252,.75);background:rgba(248,250,252,.14)}
.tag.resp{color:#7dd3fc;border-color:rgba(56,189,248,.55);background:rgba(56,189,248,.14)}

.queue-list{display:flex;flex-direction:column;gap:6px;max-height:290px;overflow:auto}
.task{display:flex;align-items:center;gap:9px;padding:8px 10px;border:1px solid var(--line);border-radius:9px;background:var(--card)}
.task.active{background:rgba(78,230,184,.12);border-color:var(--mint)}
.task.next{background:rgba(255,209,102,.08);border-color:rgba(255,209,102,.55)}
.task.completed{opacity:.52}
.task.paused{background:rgba(255,140,43,.1);border-color:var(--orange)}
.task-main{display:flex;flex-direction:column;gap:1px;min-width:0}
.task-main b{font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.task .badge{margin-left:auto;font-size:11px;padding:2px 8px;border-radius:999px;white-space:nowrap;background:#1c2938;border:1px solid var(--line2)}
.task.active .badge{color:var(--mint);border-color:var(--mint)}
.task.next .badge{color:var(--gold);border-color:var(--gold)}

.ev-filters{display:flex;gap:5px;flex-wrap:wrap}
.ev-filters button{padding:3px 8px;font-size:11.5px;border-radius:6px}
.ev-filters button.on{background:var(--mint);color:#082119;border-color:var(--mint);font-weight:700}
.events{max-height:330px;overflow:auto;display:flex;flex-direction:column;gap:4px}
.evbtn{display:flex;align-items:flex-start;gap:8px;width:100%;text-align:left;background:var(--card);border:1px solid var(--line);padding:7px 9px;border-radius:8px}
.evbtn:hover{border-color:var(--line2);background:#172330}
.evbtn.sel{border-color:var(--mint);background:rgba(78,230,184,.1)}
.ev-t{color:var(--mint);font:700 12px ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap;min-width:48px}
.ev-kind{font-size:10.5px;padding:1px 6px;border-radius:4px;font-weight:700;white-space:nowrap}
.k-queue_switch{background:rgba(78,230,184,.16);color:var(--mint)}
.k-kill{background:rgba(255,107,107,.18);color:#ff9494}
.k-outpost_down,.k-base_down{background:rgba(255,140,43,.22);color:#ffb36b}
.k-heavy_level_up,.k-heavy_combat{background:rgba(78,168,255,.18);color:#8cc8ff}
.k-small_rune,.k-large_rune{background:rgba(192,132,252,.2);color:#e0baff}
.k-base_bloom{background:rgba(255,209,102,.24);color:var(--gold)}
.k-dart_hit{background:rgba(251,191,36,.24);color:#fde047}
.k-respawn{background:rgba(56,189,248,.22);color:#7dd3fc}
.k-match_end{background:rgba(255,255,255,.14);color:#fff}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="kicker" id="kicker">RMUC 2027 V8 Realistic Physics &amp; Gold Economy · Real 2.5D CAD Replay</div>
      <h1 id="title"></h1>
      <small id="meta" class="mono"></small>
    </div>
    <div class="header-right">
      <div id="winnerBanner" class="winner-banner"></div>
      <div class="clock-box">
        <div class="clock" id="clock">00:00.0</div>
        <small id="dur" class="mono"></small>
      </div>
    </div>
  </header>

  <div class="ctrl-bar">
    <div class="row">
      <div class="btn-group">
        <button id="play">▶ 播放</button>
        <button id="prev">⏮ 上一事件</button>
        <button id="next">⏭ 下一事件</button>
        <button id="reset">↺ 回到开局</button>
        <select id="speed" title="播放倍速">
          <option value="1">1×</option>
          <option value="2">2×</option>
          <option value="5" selected>5×</option>
          <option value="15">15×</option>
        </select>
      </div>
      <div class="btn-group">
        <span id="dartBadgeB" class="pill" style="display:none"></span>
        <span id="dartBadgeR" class="pill" style="display:none"></span>
        <span id="commsBadge" class="pill"></span>
        <span id="cmdBadge" class="pill"></span>
        <span id="accBadge" class="pill"></span>
        <span id="violBadge" class="pill"></span>
      </div>
    </div>
    <div class="scrub-wrap">
      <input id="seek" type="range" min="0" max="1" value="0">
      <div id="ticks" class="ticks"></div>
    </div>
  </div>

  <div class="main-grid">
    <div class="col">
      <section>
        <div class="sec-head">
          <h2>2.5D CAD 真实赛场态势与点位控制</h2>
          <small class="mono" id="frameCounter"></small>
        </div>
        <canvas id="map" width="1120" height="600"></canvas>
        <div class="action-strip mono" id="actionStrip"></div>
        <div class="legend">
          <span class="lg"><span class="line-sw" style="background:var(--mint)"></span>蓝哨兵目标点位</span>
          <span class="lg"><span class="line-sw" style="background:#67e8f9"></span>蓝方命中</span>
          <span class="lg"><span class="line-sw" style="background:#ff8577"></span>红方命中</span>
          <span class="lg"><span class="line-sw" style="background:#fbbf24"></span>前哨/基地命中</span>
          <span class="lg"><span class="line-sw" style="background:#ff7b00;height:5px"></span>42mm 重装吊射</span>
          <span class="lg"><span class="dot" style="border:2px solid #ff9b73;background:transparent"></span>进攻姿态</span>
          <span class="lg"><span class="dot" style="border:2px solid #5ce1b8;background:transparent"></span>防御姿态</span>
          <span class="lg"><span class="dot" style="border:2px solid #ffd166;background:transparent"></span>台阶/吊射点/开花</span>
          <span class="lg v9-only" style="display:none"><span class="dot" style="border:2px dashed #fbbf24;background:rgba(255,190,60,.14)"></span>R57装配禁区</span>
          <span class="lg v9-only" style="display:none"><span class="dot" style="border:2px solid #f8fafc;background:transparent"></span>无敌护盾</span>
          <span class="lg v9-only" style="display:none"><span class="dot" style="border:2px solid #38bdf8;background:transparent"></span>复活读条</span>
        </div>
      </section>

      <section>
        <div class="sec-head">
          <h2 id="econTitle">V8 金币经济与重装装配进度（蓝 vs 红）</h2>
          <small class="mono" id="econSub"></small>
        </div>
        <div class="econ-grid" id="econGrid"></div>
      </section>

      <section>
        <div class="sec-head">
          <h2>目标点 · 堡垒开花 · 大小能量机关 · 控图总分</h2>
          <span id="centralPill" class="pill"></span>
        </div>
        <div class="score-bar-wrap" id="scoreBox"></div>
        <div class="obj-grid" id="objGrid"></div>
      </section>
    </div>

    <div class="col">
      <section>
        <div class="sec-head">
          <h2>全员 8 机器人实时血量与状态</h2>
          <small class="muted">蓝方（左） vs 红方（右）</small>
        </div>
        <div class="unit-grid" id="unitGrid"></div>
      </section>

      <section>
        <div class="sec-head">
          <h2>雷达语义任务队列</h2>
          <small id="qStatus" class="mono"></small>
        </div>
        <div class="queue-list" id="queueList"></div>
      </section>

      <section>
        <div class="sec-head">
          <h2>关键战局里程碑事件（点击跳转）</h2>
          <div class="ev-filters" id="evFilters">
            <button data-f="all" class="on">全部</button>
            <button data-f="queue">队列</button>
            <button data-f="combat">击毁/建筑</button>
            <button data-f="v8">重装/符/开花</button>
            <button data-f="v9" id="v9FilterBtn" style="display:none">飞镖/复活</button>
          </div>
        </div>
        <div class="events" id="events"></div>
      </section>
    </div>
  </div>
</div>

<script>
const DATA = __REPLAY_JSON__;
const $ = id => document.getElementById(id);
const frames = DATA.frames;
const events = DATA.events;
const GEO = DATA.geo;
const ZH = DATA.zh;
const W = GEO.map_w, H = GEO.map_h;
const [XMIN, XMAX, YMIN, YMAX] = GEO.bounds;
const SX = W / (XMAX - XMIN), SY = H / (YMAX - YMIN);
const toPx = (x, y) => [(x - XMIN) * SX, H - (y - YMIN) * SY];

function fmtClock(sec) {
  const t10 = Math.round(Math.max(0, sec) * 10);
  const mm = String(Math.floor(t10 / 600)).padStart(2, '0');
  const ss = ((t10 % 600) / 10).toFixed(1).padStart(4, '0');
  return `${mm}:${ss}`;
}

function shortRobotName(rid) {
  if (!rid) return '无';
  return ZH.robot[rid] || rid;
}

// Header & static metadata
if (DATA.v9_realistic) {
  $('kicker').textContent = 'RMUC 2027 V9 Human-Operator & Complete Rulebook · Real 2.5D CAD Replay';
  $('econTitle').textContent = 'V9 金币经济 · 重装装配 · 效用AI（蓝 vs 红）';
  $('v9FilterBtn').style.display = '';
  document.querySelectorAll('.v9-only').forEach(el => { el.style.display = ''; });
}
$('title').textContent = DATA.title;
const archMeta = (DATA.v9_realistic && DATA.archetypes)
  ? ` · AI: 蓝[${DATA.archetypes.blue}]/红[${DATA.archetypes.red}]`
  : '';
$('meta').textContent = `模型: ${DATA.model_name} · 对手: ${DATA.opponent_label} · 预设: ${DATA.preset_zh} (${DATA.preset})${archMeta} · 种子: ${DATA.seed} · 帧数: ${frames.length}`;
$('dur').textContent = `/ ${fmtClock(DATA.duration_s)} (${DATA.duration_s.toFixed(1)}s)`;
$('seek').max = Math.max(0, frames.length - 1);

const win = DATA.winner;
const wb = $('winnerBanner');
wb.className = 'winner-banner ' + win.winner_team;
wb.innerHTML = `<b>🏆 ${win.winner_label} · ${win.tier}</b><small>${win.reason}</small>`;

// Event tick marks on timeline
const KIND_COLOR = {
  queue_switch: '#4ee6b8', kill: '#ff6b6b', respawn: '#38bdf8', dart_hit: '#fbbf24',
  outpost_down: '#ff8c2b', heavy_level_up: '#4ea8ff', heavy_combat: '#38bdf8',
  small_rune: '#c084fc', large_rune: '#e879f9', base_bloom: '#ffd166',
  base_down: '#ef4444', match_end: '#ffffff'
};
const KIND_ZH = {
  queue_switch: '队列', kill: '阵亡', respawn: '复活', dart_hit: '飞镖致盲',
  outpost_down: '前哨毁', heavy_level_up: '装配升级', heavy_combat: '重装战斗',
  small_rune: '小符', large_rune: '大符', base_bloom: '基地开花',
  base_down: '基地毁', match_end: '终局'
};
const ticksEl = $('ticks');
const maxIdx = Math.max(1, frames.length - 1);
events.forEach(ev => {
  const t = document.createElement('div');
  t.className = 'tick';
  t.style.left = (ev.frame / maxIdx * 100).toFixed(2) + '%';
  t.style.background = KIND_COLOR[ev.kind] || '#4ee6b8';
  t.title = `[${fmtClock(ev.t)}] ${ev.label}`;
  ticksEl.appendChild(t);
});

const uniqueEventFrames = [...new Set(events.map(e => e.frame))].sort((a, b) => a - b);
let activeFilter = 'all';

function matchFilter(kind) {
  if (activeFilter === 'all') return true;
  if (activeFilter === 'queue') return kind === 'queue_switch' || kind === 'match_end';
  if (activeFilter === 'combat') return kind === 'kill' || kind === 'respawn' || kind === 'dart_hit' || kind === 'outpost_down' || kind === 'base_down' || kind === 'match_end';
  if (activeFilter === 'v8') return kind === 'heavy_level_up' || kind === 'heavy_combat' || kind === 'small_rune' || kind === 'large_rune' || kind === 'base_bloom';
  if (activeFilter === 'v9') return kind === 'dart_hit' || kind === 'respawn';
  return true;
}

function buildEventList() {
  const box = $('events');
  box.innerHTML = '';
  events.forEach((ev, idx) => {
    if (!matchFilter(ev.kind)) return;
    const b = document.createElement('button');
    b.className = 'evbtn';
    b.dataset.frame = String(ev.frame);
    b.innerHTML = `<span class="ev-t">${fmtClock(ev.t)}</span>
      <span class="ev-kind k-${ev.kind}">${KIND_ZH[ev.kind] || ev.kind}</span>
      <div style="min-width:0"><div><b>${ev.label}</b></div><small>${ev.detail || ''}</small></div>`;
    b.onclick = () => { pause(); cur = ev.frame; render(); };
    box.appendChild(b);
  });
  highlightNearestEvent();
}

$('evFilters').querySelectorAll('button').forEach(btn => {
  btn.onclick = () => {
    activeFilter = btn.dataset.f;
    $('evFilters').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === btn));
    buildEventList();
  };
});

function highlightNearestEvent() {
  let best = null;
  let bestFrame = -1;
  $('events').querySelectorAll('.evbtn').forEach(b => {
    const f = Number(b.dataset.frame);
    b.classList.remove('sel');
    if (f <= cur && f >= bestFrame) { bestFrame = f; best = b; }
  });
  if (best) best.classList.add('sel');
}

// Embedded real 2.5D CAD PNG background
const bgImg = new Image();
let bgReady = false;
bgImg.onload = () => { bgReady = true; render(); };
bgImg.src = DATA.bg_png;

const canvas = $('map');
const ctx = canvas.getContext('2d');

function drawHex(cx, cy, r) {
  ctx.beginPath();
  for (let k = 0; k < 6; k++) {
    const a = (Math.PI / 3) * k;
    const px = cx + r * Math.cos(a), py = cy + r * Math.sin(a);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function drawDiamond(cx, cy, rx, ry) {
  ctx.beginPath();
  ctx.moveTo(cx, cy - ry);
  ctx.lineTo(cx + rx, cy);
  ctx.lineTo(cx, cy + ry);
  ctx.lineTo(cx - rx, cy);
  ctx.closePath();
}

function drawOctagon(cx, cy, r) {
  ctx.beginPath();
  for (let k = 0; k < 8; k++) {
    const a = (Math.PI / 4) * k + Math.PI / 8;
    const px = cx + r * Math.cos(a), py = cy + r * Math.sin(a);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function drawRays(hits, alpha) {
  if (!hits || !hits.length) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  for (const h of hits) {
    const [x0, y0] = toPx(h.from[0], h.from[1]);
    const [x1, y1] = toPx(h.to[0], h.to[1]);
    const isLob = h.team === 'lob';
    const isDart = h.team === 'dart';
    let col = '#67e8f9', lw = 2.6;
    if (h.team === 'red') { col = '#ff8577'; lw = 2.6; }
    else if (h.team === 'outpost') { col = '#fbbf24'; lw = 3.2; }
    else if (h.team === 'base') { col = '#f59e0b'; lw = 3.5; }
    else if (isLob) { col = '#ff7b00'; lw = 5.5; }
    else if (isDart) { col = '#e16eff'; lw = 4.5; }

    if (isLob || isDart) {
      ctx.save();
      ctx.strokeStyle = isDart ? 'rgba(225,110,255,0.35)' : 'rgba(255,140,43,0.35)';
      ctx.lineWidth = 10;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
    }
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();

    // Impact ring
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(x1, y1, (isLob || isDart) ? 6 : 3.5, 0, Math.PI * 2); ctx.fill();

    if (alpha >= 0.8) {
      const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5;
      ctx.font = (isLob || isDart) ? '700 12px monospace' : '700 11px monospace';
      ctx.fillStyle = isDart ? '#f5c2ff' : (isLob ? '#ffd166' : '#fff3c4');
      const txt = isDart ? `飞镖 -${Math.round(h.dmg)}` : (isLob ? `42mm吊射 -${Math.round(h.dmg)}` : `-${Math.round(h.dmg)}`);
      ctx.fillText(txt, mx + 5, my - 5);
    }
  }
  ctx.restore();
}

function drawMap(fi) {
  const f = frames[fi];
  ctx.clearRect(0, 0, W, H);
  if (bgReady) {
    ctx.drawImage(bgImg, 0, 0, W, H);
  } else {
    ctx.fillStyle = '#18222e';
    ctx.fillRect(0, 0, W, H);
  }

  // Subtle center line
  const [cx0, cyTop] = toPx(0, YMAX);
  const [cx1, cyBot] = toPx(0, YMIN);
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.setLineDash([4, 6]);
  ctx.beginPath(); ctx.moveTo(cx0, cyTop); ctx.lineTo(cx1, cyBot); ctx.stroke();
  ctx.restore();

  // Tunnels
  ctx.save();
  for (const [tx0, tx1, ty0, ty1] of GEO.tunnels) {
    const [p0x, p0y] = toPx(tx0, ty1);
    const [p1x, p1y] = toPx(tx1, ty0);
    ctx.fillStyle = 'rgba(210,165,70,0.08)';
    ctx.strokeStyle = 'rgba(218,170,74,0.65)';
    ctx.lineWidth = 1.2;
    ctx.fillRect(p0x, p0y, p1x - p0x, p1y - p0y);
    ctx.strokeRect(p0x, p0y, p1x - p0x, p1y - p0y);
  }
  // 3-step heavy stairs
  for (const [sx0, sx1, sy0, sy1] of GEO.stairs) {
    const [p0x, p0y] = toPx(sx0, sy1);
    const [p1x, p1y] = toPx(sx1, sy0);
    ctx.fillStyle = 'rgba(255,215,75,0.16)';
    ctx.strokeStyle = '#ffd74b';
    ctx.lineWidth = 2;
    ctx.fillRect(p0x, p0y, p1x - p0x, p1y - p0y);
    ctx.strokeRect(p0x, p0y, p1x - p0x, p1y - p0y);
  }
  // Fortress-front 2-step stairs to Central Highland
  if (GEO.central_stairs) {
    GEO.central_stairs.forEach(([sx0, sx1, sy0, sy1], idx) => {
      const [p0x, p0y] = toPx(sx0, sy1);
      const [p1x, p1y] = toPx(sx1, sy0);
      ctx.fillStyle = 'rgba(92,225,184,0.12)';
      ctx.strokeStyle = 'rgba(92,225,184,0.78)';
      ctx.lineWidth = 1.6;
      ctx.fillRect(p0x, p0y, p1x - p0x, p1y - p0y);
      ctx.strokeRect(p0x, p0y, p1x - p0x, p1y - p0y);
      const midX = (p0x + p1x) * 0.5;
      ctx.beginPath(); ctx.moveTo(midX, p0y + 2); ctx.lineTo(midX, p1y - 2); ctx.stroke();
      ctx.font = '700 10px sans-serif';
      ctx.fillStyle = '#86efac';
      ctx.textAlign = 'center';
      ctx.fillText(idx === 0 ? '红二级台阶' : '蓝二级台阶', midX, p0y - 4);
    });
  }
  // 1-step stairs directly in front of the Bumpy Road (起伏路段)
  if (GEO.one_step_stairs) {
    GEO.one_step_stairs.forEach(([sx0, sx1, sy0, sy1], idx) => {
      const [p0x, p0y] = toPx(sx0, sy1);
      const [p1x, p1y] = toPx(sx1, sy0);
      ctx.fillStyle = 'rgba(110,220,255,0.12)';
      ctx.strokeStyle = 'rgba(110,220,255,0.82)';
      ctx.lineWidth = 1.6;
      ctx.fillRect(p0x, p0y, p1x - p0x, p1y - p0y);
      ctx.strokeRect(p0x, p0y, p1x - p0x, p1y - p0y);
      ctx.font = '700 10px sans-serif';
      ctx.fillStyle = '#7dd3fc';
      ctx.textAlign = 'center';
      ctx.fillText(idx === 0 ? '红一级台阶' : '蓝一级台阶', (p0x + p1x) * 0.5, idx === 0 ? p1y + 11 : p0y - 4);
    });
  }
  ctx.restore();

  // Central highland buff indicator
  const [cbx, cby] = toPx(GEO.central_buff[0], GEO.central_buff[1]);
  ctx.save();
  const cbOwner = f.score.cb;
  ctx.strokeStyle = cbOwner === 1 ? 'rgba(78,168,255,0.85)' : (cbOwner === -1 ? 'rgba(255,107,107,0.85)' : 'rgba(200,215,230,0.35)');
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.arc(cbx, cby, 24, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = '700 11px sans-serif';
  ctx.fillStyle = cbOwner === 1 ? '#8cc8ff' : (cbOwner === -1 ? '#ff9c9c' : '#9fb2c7');
  ctx.textAlign = 'center';
  ctx.fillText(cbOwner === 1 ? '中央·蓝控' : (cbOwner === -1 ? '中央·红控' : '中央高地'), cbx, cby + 36);
  ctx.restore();

  // V9 R57 Assembly Restricted Zones (r=1.15m) & Spring/Workbench markers
  if (GEO.assembly_zones && GEO.assembly_zones.enabled) {
    const arx = GEO.assembly_zones.radius_m * SX;
    const ary = GEO.assembly_zones.radius_m * SY;
    for (const [team, lbl, tint] of [
      ['blue', '蓝装配兑矿区(R57)', 'rgba(96,178,255,0.72)'],
      ['red', '红装配兑矿区(R57)', 'rgba(255,120,115,0.72)'],
    ]) {
      const pt = GEO.assembly_zones[team];
      if (!pt) continue;
      const [ax, ay] = toPx(pt[0], pt[1]);
      ctx.save();
      ctx.fillStyle = 'rgba(251,191,36,0.08)';
      ctx.beginPath(); ctx.ellipse(ax, ay, arx, ary, 0, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(251,191,36,0.82)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.ellipse(ax, ay, arx, ary, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = tint;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 5]);
      ctx.beginPath(); ctx.ellipse(ax, ay, Math.max(4, arx - 3), Math.max(4, ary - 3), 0, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '700 10px sans-serif';
      ctx.fillStyle = '#fcd34d';
      ctx.textAlign = 'center';
      ctx.fillText(lbl, ax, ay + ary + 12);
      ctx.restore();
    }
  }
  if (GEO.resource_stations && GEO.workbenches) {
    for (const [team, sLbl, wLbl, col, dxS, dyS, dxW, dyW, align] of [
      ['blue', '蓝泉水(取矿)', '蓝工作台', '#6ee7b7', -12, -10, -12, 16, 'right'],
      ['red', '红泉水(取矿)', '红工作台', '#fca5a5', 12, 14, 12, -10, 'left'],
    ]) {
      const spt = GEO.resource_stations[team];
      const wpt = GEO.workbenches[team];
      if (spt) {
        const [sx, sy] = toPx(spt[0], spt[1]);
        ctx.save();
        ctx.strokeStyle = col; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = '#5eead4';
        ctx.beginPath(); ctx.arc(sx, sy, 2.8, 0, Math.PI * 2); ctx.fill();
        ctx.font = '700 10px sans-serif'; ctx.fillStyle = '#99f6e4'; ctx.textAlign = align;
        ctx.fillText(sLbl, sx + dxS, sy + dyS);
        ctx.restore();
      }
      if (wpt) {
        const [wx, wy] = toPx(wpt[0], wpt[1]);
        ctx.save();
        ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.5;
        ctx.strokeRect(wx - 5, wy - 5, 10, 10);
        ctx.font = '700 10px sans-serif'; ctx.fillStyle = '#fde68a'; ctx.textAlign = align;
        ctx.fillText(wLbl, wx + dxW, wy + dyW);
        ctx.restore();
      }
    }
  }

  // Heavy lob spots B1-B3 / R1-R3
  for (const [team, prefix, col] of [['blue', 'B', '#8cc8ff'], ['red', 'R', '#ff9c9c']]) {
    const spots = GEO.lob_spots[team];
    const activeLob = GEO.lob_enabled[team];
    const activeIdx = team === 'blue' ? f.econ.b_lidx : f.econ.r_lidx;
    spots.forEach((pt, idx) => {
      const [lx, ly] = toPx(pt[0], pt[1]);
      const isChosen = activeLob && idx === activeIdx;
      ctx.save();
      ctx.strokeStyle = isChosen ? '#ff8c2b' : 'rgba(245,215,75,0.75)';
      ctx.lineWidth = isChosen ? 2.5 : 1.5;
      if (isChosen) {
        ctx.fillStyle = 'rgba(255,140,43,0.18)';
        ctx.beginPath(); ctx.arc(lx, ly, 12, 0, Math.PI * 2); ctx.fill();
      }
      ctx.beginPath(); ctx.arc(lx, ly, 8.5, 0, Math.PI * 2); ctx.stroke();
      ctx.font = '700 11px monospace';
      ctx.fillStyle = isChosen ? '#ffd166' : col;
      ctx.fillText(`${prefix}${idx + 1}${isChosen ? '★' : ''}`, lx + 11, ly + 4);
      ctx.restore();
    });
  }

  // Small & Large Power Runes
  const rn = f.rune;
  for (const [team, lbl, col, sp, sa, sr, lt, lp, lr, latk] of [
    ['blue', '蓝符', '#4ea8ff', rn.b_sp, rn.b_sa, rn.b_sr, rn.b_lt, rn.b_lp, rn.b_lr, rn.b_latk],
    ['red', '红符', '#ff6b6b', rn.r_sp, rn.r_sa, rn.r_sr, rn.r_lt, rn.r_lp, rn.r_lr, rn.r_latk],
  ]) {
    const [rx, ry] = toPx(GEO.rune[team][0], GEO.rune[team][1]);
    ctx.save();
    ctx.strokeStyle = lr > 0 ? '#e879f9' : col;
    ctx.lineWidth = lr > 0 ? 2.5 : 1.8;
    ctx.beginPath(); ctx.arc(rx, ry, 13, 0, Math.PI * 2); ctx.stroke();
    if (lr > 0) {
      ctx.fillStyle = 'rgba(232,121,249,0.35)';
      ctx.beginPath(); ctx.arc(rx, ry, 17, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#e879f9';
      ctx.beginPath(); ctx.arc(rx, ry, 6.5, 0, Math.PI * 2); ctx.fill();
    } else if (sa) {
      ctx.fillStyle = '#ffd166';
      ctx.beginPath(); ctx.arc(rx, ry, 6, 0, Math.PI * 2); ctx.fill();
    }
    if (lp > 0 && lr <= 0) {
      const pct = Math.min(1, lp / GEO.caps.large_rune_s);
      ctx.strokeStyle = '#e879f9'; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(rx, ry, 17, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * pct); ctx.stroke();
    } else if (sp > 0 && !sa) {
      const pct = Math.min(1, sp / GEO.caps.small_rune_s);
      ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(rx, ry, 17, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * pct); ctx.stroke();
    }
    ctx.font = '700 11px sans-serif';
    ctx.textAlign = 'center';
    let rtxt = lbl;
    if (lr > 0) rtxt = `${lbl} 大符${lr.toFixed(0)}s(${Math.round(latk * 100)}%)`;
    else if (sr > 0) rtxt = `${lbl} 小符${sr.toFixed(0)}s`;
    else if (lt > 0) rtxt = `${lbl} 大符×${lt}`;
    else if (sa) rtxt = `${lbl}✓`;
    ctx.fillStyle = lr > 0 ? '#f0abfc' : col;
    ctx.fillText(rtxt, rx, ry + 26);
    ctx.restore();
  }

  // Outposts (HP + Full-Control Shield; color & label follow actual rebuilt owner!)
  for (const [team, hp, fc, own] of [
    ['blue', f.obj.bo, f.obj.bo_fc, f.obj.bo_own || 'blue'],
    ['red', f.obj.ro, f.obj.ro_fc, f.obj.ro_own || 'red'],
  ]) {
    const col = own === 'blue' ? '#4ea8ff' : '#ff6b6b';
    const lbl = (hp > 0 && own !== team) ? (own === 'red' ? '红占前哨' : '蓝占前哨') : (team === 'blue' ? '蓝前哨' : '红前哨');
    const [ox, oy] = toPx(GEO.outpost[team][0], GEO.outpost[team][1]);
    ctx.save();
    if (fc && hp > 0) {
      ctx.strokeStyle = own === 'blue' ? 'rgba(103,232,249,0.9)' : 'rgba(255,150,150,0.9)';
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(ox, oy, 18, 0, Math.PI * 2); ctx.stroke();
    }
    drawDiamond(ox, oy, 11, 13);
    ctx.fillStyle = hp > 0 ? col : '#4a5565';
    ctx.strokeStyle = '#edf6ff';
    ctx.lineWidth = 1.6;
    ctx.fill(); ctx.stroke();
    ctx.font = '700 11px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = hp > 0 ? col : '#8695a6';
    ctx.fillText(`${lbl} ${Math.round(hp)}${fc && hp > 0 ? ' 🛡' : ''}`, ox, oy + 26);
    ctx.restore();
  }

  // Bases (HP + Gold Bloom Halo)
  for (const [team, lbl, hp, open, col] of [
    ['blue', '蓝基地', f.obj.bb, f.obj.bb_open, '#4ea8ff'],
    ['red', '红基地', f.obj.rb, f.obj.rb_open, '#ff6b6b'],
  ]) {
    const [bx, by] = toPx(GEO.base[team][0], GEO.base[team][1]);
    ctx.save();
    if (open) {
      ctx.fillStyle = 'rgba(255,209,102,0.22)';
      ctx.beginPath(); ctx.arc(bx, by, 28, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#ffd166';
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.arc(bx, by, 24, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    }
    drawOctagon(bx, by, 16);
    ctx.fillStyle = hp > 0 ? (team === 'blue' ? '#1f4e84' : '#7a232b') : '#3a4452';
    ctx.strokeStyle = open ? '#ffd166' : col;
    ctx.lineWidth = 2.2;
    ctx.fill(); ctx.stroke();
    ctx.font = '700 11px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = open ? '#ffd166' : '#e4eef8';
    ctx.fillText(`${lbl} ${Math.round(hp)}`, bx, by + 30);
    if (open) {
      ctx.fillStyle = '#ffd166';
      ctx.fillText('★开花!', bx, by - 22);
    }
    ctx.restore();
  }

  // Fortresses (Hex + 10s Capture Arc + Defender)
  for (const [team, lbl, prog, defId, open, col] of [
    ['blue', '蓝堡垒', f.fort.b_prog, f.fort.b_def, f.obj.bb_open, '#4ea8ff'],
    ['red', '红堡垒', f.fort.r_prog, f.fort.r_def, f.obj.rb_open, '#ff6b6b'],
  ]) {
    const [fx, fy] = toPx(GEO.fortress[team][0], GEO.fortress[team][1]);
    ctx.save();
    drawHex(fx, fy, 13);
    ctx.fillStyle = team === 'blue' ? 'rgba(40,68,100,0.85)' : 'rgba(92,38,44,0.85)';
    ctx.strokeStyle = open ? '#ffd166' : col;
    ctx.lineWidth = 2;
    ctx.fill(); ctx.stroke();

    if (prog > 0 && !open) {
      const pct = Math.min(1, prog / GEO.caps.fort_capture_s);
      ctx.strokeStyle = '#ffc440';
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.arc(fx, fy, 18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * pct);
      ctx.stroke();
    }
    if (defId) {
      ctx.strokeStyle = '#5ce1b8';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(fx, fy, 16, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.font = '700 11px sans-serif';
    ctx.textAlign = 'center';
    let ftxt = lbl;
    if (open) ftxt += '(已开花)';
    else if (prog > 0) ftxt += ` ${prog.toFixed(1)}s`;
    ctx.fillStyle = open ? '#ffd166' : col;
    ctx.fillText(ftxt, fx, fy + 26);
    if (defId) {
      ctx.fillStyle = '#5ce1b8';
      ctx.fillText(`守:${shortRobotName(defId).replace('号步兵', '步')}`, fx, fy - 18);
    }
    ctx.restore();
  }

  // Sentry trails (last 28 frames)
  for (const [rid, col] of [['blue_sentry', 'rgba(78,168,255,0.55)'], ['red_sentry', 'rgba(255,107,107,0.45)']]) {
    const start = Math.max(0, fi - 28);
    ctx.save();
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    for (let k = start; k <= fi; k++) {
      const r = frames[k].robots[rid];
      if (!r || !r.alive) { started = false; continue; }
      const [px, py] = toPx(r.x, r.y);
      if (!started) { ctx.moveTo(px, py); started = true; } else { ctx.lineTo(px, py); }
    }
    ctx.stroke();
    ctx.restore();
  }

  // Blue sentry 6.5m range ring & dashed goal_xy_m
  const bs = f.robots.blue_sentry;
  if (bs && bs.alive) {
    const [bx, by] = toPx(bs.x, bs.y);
    const [gx, gy] = toPx(f.goal[0], f.goal[1]);
    ctx.save();
    ctx.strokeStyle = 'rgba(78,168,255,0.34)';
    ctx.fillStyle = 'rgba(78,168,255,0.04)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.ellipse(bx, by, 6.5 * SX, 6.5 * SY, 0, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();

    ctx.strokeStyle = '#4ee6b8';
    ctx.lineWidth = 2.6;
    ctx.setLineDash([7, 5]);
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(gx, gy); ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#4ee6b8';
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.arc(gx, gy, 8, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(gx - 12, gy); ctx.lineTo(gx + 12, gy); ctx.moveTo(gx, gy - 12); ctx.lineTo(gx, gy + 12); ctx.stroke();

    ctx.font = '700 11.5px monospace';
    ctx.fillStyle = '#4ee6b8';
    const glbl = `goal(${f.goal[0].toFixed(1)},${f.goal[1].toFixed(1)})`;
    ctx.textAlign = gx > W - 150 ? 'right' : 'left';
    ctx.fillText(glbl, gx > W - 150 ? gx - 13 : gx + 13, gy - 6);
    ctx.restore();
  }

  // Hit rays (previous frame faded + current frame bright)
  if (fi > 0) drawRays(frames[fi - 1].hits, 0.30);
  drawRays(f.hits, 0.96);

  // All 8 robots with HP bars & posture rings
  const order = ['blue_standard_2', 'red_standard_2', 'blue_standard', 'red_standard', 'blue_hero_engineer', 'red_hero_engineer', 'blue_sentry', 'red_sentry'];
  for (const rid of order) {
    const r = f.robots[rid];
    if (!r) continue;
    const [px, py] = toPx(r.x, r.y);
    const isBlue = rid.startsWith('blue');
    const isSentry = rid.endsWith('sentry');
    const isHeavy = rid.includes('hero');
    const rad = isSentry ? 12.5 : (isHeavy ? 10 : 8);

    ctx.save();
    // Rune aura ring
    if (r.alive && ((isBlue && (rn.b_sr > 0 || rn.b_lr > 0)) || (!isBlue && (rn.r_sr > 0 || rn.r_lr > 0)))) {
      const hasLarge = isBlue ? rn.b_lr > 0 : rn.r_lr > 0;
      ctx.strokeStyle = hasLarge ? '#e879f9' : '#ffd166';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(px, py, rad + 6.5, 0, Math.PI * 2); ctx.stroke();
    }
    // Sentry posture ring
    if (r.alive && isSentry && r.posture) {
      if (r.posture === 'ATTACK') {
        ctx.strokeStyle = '#ff8c2b'; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(px, py, rad + 3.5, 0, Math.PI * 2); ctx.stroke();
      } else if (r.posture === 'DEFENSE') {
        ctx.strokeStyle = '#4ee6b8'; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(px, py, rad + 3.5, 0, Math.PI * 2); ctx.stroke();
      } else {
        ctx.strokeStyle = 'rgba(220,235,250,0.65)'; ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.arc(px, py, rad + 3.5, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    // Robot body
    ctx.fillStyle = r.alive ? (isBlue ? '#3b9eff' : '#ff5e5e') : '#4d5866';
    ctx.strokeStyle = r.alive ? (isSentry ? '#ffffff' : '#0f1720') : '#29323d';
    ctx.lineWidth = isSentry ? 2.2 : 1.6;
    ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    // V9 Invulnerability white shield ring
    if (r.alive && r.invuln) {
      ctx.strokeStyle = 'rgba(248,250,252,0.95)';
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.arc(px, py, rad + 3.5, 0, Math.PI * 2); ctx.stroke();
    }
    // V9 Weakened dashed gray ring
    if (r.alive && r.weak) {
      ctx.strokeStyle = 'rgba(148,163,184,0.9)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(px, py, rad + 6, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    } else if (r.alive && ((r.ldef || 0) > 0 || (r.lcool || 1) > 1)) {
      ctx.strokeStyle = (r.ldef >= 0.49) ? '#fbbf24' : ((r.ldef > 0) ? '#4ee6b8' : '#7dd3fc');
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(px, py, rad + 5.5, 0, Math.PI * 2); ctx.stroke();
    }
    // V9 Dead robot respawn progress arc (all roles including Sentry under §5.3.2)
    if (!r.alive && r.resp_p > 0) {
      ctx.strokeStyle = 'rgba(71,85,105,0.75)';
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(px, py, rad + 5, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(px, py, rad + 5, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, r.resp_p));
      ctx.stroke();
    }

    if (!r.alive) {
      ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(px - 4, py - 4); ctx.lineTo(px + 4, py + 4); ctx.moveTo(px + 4, py - 4); ctx.lineTo(px - 4, py + 4); ctx.stroke();
    }

    // Mini HP bar
    const bw = isSentry ? 38 : (isHeavy ? 34 : 28);
    const bx0 = px - bw / 2, by0 = py - rad - 12;
    ctx.fillStyle = 'rgba(12,18,26,0.9)';
    ctx.fillRect(bx0 - 1, by0 - 1, bw + 2, 7);
    const frac = Math.max(0, Math.min(1, r.hp / Math.max(1, r.mhp)));
    if (frac > 0) {
      ctx.fillStyle = isBlue ? '#4ee6b8' : '#ff7b7b';
      ctx.fillRect(bx0, by0, bw * frac, 5);
    }

    // Tag
    const shortTag = rid
      .replace('blue_', '蓝').replace('red_', '红')
      .replace('sentry', '哨').replace('hero_engineer', '重')
      .replace('standard_2', '步2').replace('standard', '步1');
    const baseTag = (isHeavy || (!isSentry && r.lvl > 0)) ? `${shortTag}L${r.lvl}` : shortTag;
    ctx.font = '700 11.5px sans-serif';
    ctx.fillStyle = r.alive ? '#ecf5ff' : '#8595a6';
    ctx.fillText(baseTag, px + rad + 5, py + 4);
    if (r.alive && r.weak) {
      const tw = ctx.measureText(baseTag).width;
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(' [虚]', px + rad + 5 + tw, py + 4);
    } else if (r.alive && r.spin) {
      const tw = ctx.measureText(baseTag).width;
      ctx.fillStyle = '#67e8f9';
      ctx.fillText(' [陀]', px + rad + 5 + tw, py + 4);
    } else if (!r.alive && !isSentry && r.resp_p > 0) {
      const tw = ctx.measureText(baseTag).width;
      ctx.fillStyle = '#7dd3fc';
      ctx.fillText(` ${Math.round(r.resp_p * 100)}%`, px + rad + 5 + tw, py + 4);
    }
    ctx.restore();
  }

  // V9 Live Dart Blindness top-of-map alert pills
  const dt = f.dart;
  if (dt && (dt.b_blind > 0 || dt.r_blind > 0)) {
    const pills = [];
    if (dt.b_blind > 0) pills.push({ txt: `⚡ 蓝方致盲 ${dt.b_blind.toFixed(1)}s`, bg: 'rgba(20,38,64,0.92)', bd: '#60a5fa' });
    if (dt.r_blind > 0) pills.push({ txt: `⚡ 红方致盲 ${dt.r_blind.toFixed(1)}s`, bg: 'rgba(64,22,28,0.92)', bd: '#f87171' });
    ctx.save();
    ctx.font = '700 13px sans-serif';
    const gap = 10;
    const widths = pills.map(p => ctx.measureText(p.txt).width + 24);
    const totalW = widths.reduce((a, b) => a + b, 0) + gap * (pills.length - 1);
    let xCur = (W - totalW) * 0.5;
    pills.forEach((p, idx) => {
      const pw = widths[idx], ph = 26, y0 = 10, r0 = 13;
      ctx.beginPath();
      ctx.moveTo(xCur + r0, y0);
      ctx.lineTo(xCur + pw - r0, y0);
      ctx.quadraticCurveTo(xCur + pw, y0, xCur + pw, y0 + r0);
      ctx.quadraticCurveTo(xCur + pw, y0 + ph, xCur + pw - r0, y0 + ph);
      ctx.lineTo(xCur + r0, y0 + ph);
      ctx.quadraticCurveTo(xCur, y0 + ph, xCur, y0 + r0);
      ctx.quadraticCurveTo(xCur, y0, xCur + r0, y0);
      ctx.closePath();
      ctx.fillStyle = p.bg;
      ctx.fill();
      ctx.strokeStyle = p.bd;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ctx.fillStyle = '#fde047';
      ctx.textAlign = 'center';
      ctx.fillText(p.txt, xCur + pw * 0.5, y0 + 17.5);
      xCur += pw + gap;
    });
    ctx.restore();
  }
}

function renderHUD(fi) {
  const f = frames[fi];
  $('seek').value = fi;
  $('clock').textContent = fmtClock(f.t);
  $('frameCounter').textContent = `帧 ${fi + 1}/${frames.length} · ${f.t.toFixed(1)}s`;

  // Badges
  const dart = f.dart || { b_blind: 0, r_blind: 0, b_hits: 0, r_hits: 0 };
  const dbB = $('dartBadgeB');
  const dbR = $('dartBadgeR');
  if (dart.b_blind > 0) {
    dbB.style.display = '';
    dbB.textContent = `⚡ 蓝方致盲 ${dart.b_blind.toFixed(1)}s (受镖${dart.b_hits})`;
    dbB.className = 'pill dart';
  } else if (DATA.v9_realistic && dart.b_hits > 0) {
    dbB.style.display = '';
    dbB.textContent = `🎯 蓝受镖 ×${dart.b_hits}`;
    dbB.className = 'pill blue';
  } else {
    dbB.style.display = 'none';
  }
  if (dart.r_blind > 0) {
    dbR.style.display = '';
    dbR.textContent = `⚡ 红方致盲 ${dart.r_blind.toFixed(1)}s (受镖${dart.r_hits})`;
    dbR.className = 'pill dart';
  } else if (DATA.v9_realistic && dart.r_hits > 0) {
    dbR.style.display = '';
    dbR.textContent = `🎯 红受镖 ×${dart.r_hits}`;
    dbR.className = 'pill red';
  } else {
    dbR.style.display = 'none';
  }

  const cb = $('commsBadge');
  cb.textContent = f.comms ? '📡 雷达通信: 在线' : '📵 雷达通信: 断联 (6.5m本地)';
  cb.className = 'pill ' + (f.comms ? 'ok' : 'warn');

  const cmdB = $('cmdBadge');
  cmdB.textContent = f.aligned ? '✓ 符合雷达语义' : '• 自主避险权衡';
  cmdB.className = 'pill ' + (f.aligned ? 'ok' : 'warn');

  const accB = $('accBadge');
  accB.textContent = `听指挥 ${(f.cmd_acc * 100).toFixed(1)}%`;
  accB.className = 'pill blue';

  const vB = $('violBadge');
  vB.textContent = `禁区违规: ${f.viol}`;
  vB.className = 'pill ' + (f.viol === 0 ? 'ok' : 'bad');

  // Action telemetry strip
  const bs = f.robots.blue_sentry;
  const actZh = ZH.action[f.act] || f.act;
  $('actionStrip').innerHTML = `
    <span>动作: <b style="color:var(--mint)">${actZh}</b> <small>(${f.act})</small></span>
    <span>偏移: <b>(${f.off[0] >= 0 ? '+' : ''}${f.off[0].toFixed(2)}, ${f.off[1] >= 0 ? '+' : ''}${f.off[1].toFixed(2)})</b> → 点位 <b>(${f.goal[0].toFixed(2)}, ${f.goal[1].toFixed(2)})m</b></span>
    <span>姿态: <b>${bs.posture || '-'}</b> · 锁定: <b>${shortRobotName(bs.locked)}</b> · 热量: <b>${(bs.heat || 0).toFixed(0)}/${(bs.mheat || 260).toFixed(0)}</b></span>
  `;

  // V8 Economy & Assembly Panel
  const ec = f.econ;
  const bHe = f.robots.blue_hero_engineer, rHe = f.robots.red_hero_engineer;
  const bSn = f.robots.blue_sentry, rSn = f.robots.red_sentry;
  $('econSub').textContent = `17mm上限 ${GEO.caps.ammo_17} · 42mm上限 ${GEO.caps.ammo_42}`;
  const phaseLabel = (p, leg) => p === 'MINING'
    ? (leg === 'pickup' ? ['泉水取矿', 'mine'] : ['中央兑矿', 'mine'])
    : (p === 'MOUNTING' ? ['工作台装炮管', 'mount'] : ['42mm战斗', 'combat']);
  const teamEconCard = (side, name, g, ge, p10, defB, b17, b42, lidx, sn, he) => {
    const [pTxt, pCls] = phaseLabel(he.phase, he.leg);
    const lobTag = GEO.lob_enabled[side] ? ` · 吊射${side === 'blue' ? 'B' : 'R'}${lidx + 1}` : ' · 前线';
    const archTag = (DATA.v9_realistic && DATA.archetypes && DATA.archetypes[side])
      ? `<span class="tag" style="margin-left:4px;color:var(--mint)">AI:${DATA.archetypes[side]}</span>`
      : '';
    const segs = [1, 2, 3, 4].map(k => `<div class="asm-seg ${he.lvl >= k ? (side === 'blue' ? 'on-b' : 'on-r') : ''}"></div>`).join('');
    return `<div class="team-card ${side}">
      <div class="row">
        <b style="color:var(--${side})">${name}</b>
        <span><span class="tag ${pCls}">L${he.lvl} · ${pTxt}${lobTag}</span>${archTag}</span>
      </div>
      <div class="asm-bar">${segs}</div>
      <div class="kv-grid">
        <div class="kv"><small>当前金币 / 累计获得</small><b>${g.toFixed(0)}G <small>/ ${ge.toFixed(0)}G</small></b></div>
        <div class="kv"><small>装配被动 / 全队防增益</small><b>+${p10.toFixed(0)}G/10s <small>· +${(defB * 100).toFixed(0)}%</small></b></div>
        <div class="kv"><small>已购弹药 17mm / 42mm</small><b>${b17} <small>/ ${b42}</small></b></div>
        <div class="kv"><small>哨兵弹药 / 重装42mm</small><b>${sn.ammo}${sn.prem ? `(+${sn.prem})` : ''} <small>/ ${he.ammo}${he.prem ? `(+${he.prem})` : ''}</small></b></div>
      </div>
    </div>`;
  };
  $('econGrid').innerHTML =
    teamEconCard('blue', '蓝方经济与重装', ec.b_g, ec.b_ge, ec.b_p10, ec.b_def, ec.b_17, ec.b_42, ec.b_lidx, bSn, bHe) +
    teamEconCard('red', '红方经济与重装', ec.r_g, ec.r_ge, ec.r_p10, ec.r_def, ec.r_17, ec.r_42, ec.r_lidx, rSn, rHe);

  // Objectives / Fortress / Runes / Control Score Panel
  const sc = f.score, ob = f.obj, ft = f.fort, rn = f.rune;
  const cbPill = $('centralPill');
  cbPill.textContent = sc.cb === 1 ? '中央高地: 蓝方占领' : (sc.cb === -1 ? '中央高地: 红方占领' : '中央高地: 中立');
  cbPill.className = 'pill ' + (sc.cb === 1 ? 'blue' : (sc.cb === -1 ? 'red' : ''));

  const bTot = sc.bc + sc.bm, rTot = sc.rc + sc.rm;
  const bPct = (bTot + rTot) > 0.01 ? (bTot / (bTot + rTot) * 100) : 50;
  $('scoreBox').innerHTML = `
    <div class="row mono" style="font-size:12.5px">
      <span style="color:var(--blue)"><b>蓝方总分 ${bTot.toFixed(1)}</b> <small>(控图 ${sc.bc.toFixed(1)} + 采矿 ${sc.bm.toFixed(1)})</small></span>
      <span style="color:var(--red)"><b>红方总分 ${rTot.toFixed(1)}</b> <small>(控图 ${sc.rc.toFixed(1)} + 采矿 ${sc.rm.toFixed(1)})</small></span>
    </div>
    <div class="dual-bar"><div class="dual-b" style="width:${bPct.toFixed(1)}%"></div><div class="dual-r" style="width:${(100 - bPct).toFixed(1)}%"></div></div>
  `;

  const fortUnlockTxt = f.t < GEO.caps.fort_unlock_s ? `未解锁 (${(GEO.caps.fort_unlock_s - f.t).toFixed(0)}s后)` : '已解锁';
  const runeStr = (sp, sa, sr, lt, lp, lr, latk, ldef, lcl) => {
    const sPart = sr > 0 ? `小符生效 ${sr.toFixed(1)}s (-25%伤)` : (sa ? '小符已用' : (sp > 0 ? `小符读条 ${sp.toFixed(1)}/${GEO.caps.small_rune_s}s` : '小符未激活'));
    const lPart = lr > 0 ? `大符 ${lr.toFixed(1)}s (${Math.round(latk * 100)}%攻/+${Math.round(ldef * 100)}%防/${lcl}×冷)` : (lp > 0 ? `大符读条 ${lp.toFixed(1)}/${GEO.caps.large_rune_s}s` : `大符令牌 ×${lt}`);
    return `<div>${sPart}</div><div style="color:${lr > 0 ? '#e879f9' : 'var(--muted)'}">${lPart}</div>`;
  };

  $('objGrid').innerHTML = `
    <div class="mini-card">
      <div class="row"><b>蓝方前哨站</b><span class="mono">${ob.bo.toFixed(0)} / ${GEO.caps.outpost_hp} ${ob.bo_fc && ob.bo > 0 ? '<span class="tag def">🛡满控盾</span>' : ''}</span></div>
      <div class="bar-bg"><div class="bar-fg bar-b" style="width:${(ob.bo / GEO.caps.outpost_hp * 100).toFixed(1)}%"></div></div>
      <div class="row" style="margin-top:8px"><b>蓝方基地</b><span class="mono">${ob.bb.toFixed(0)} / ${GEO.caps.base_hp} ${ob.bb_open ? '<span class="tag mount">★开花</span>' : ''}</span></div>
      <div class="bar-bg"><div class="bar-fg ${ob.bb_open ? 'bar-g' : 'bar-b'}" style="width:${(ob.bb / GEO.caps.base_hp * 100).toFixed(1)}%"></div></div>
    </div>
    <div class="mini-card">
      <div class="row"><b>红方前哨站</b><span class="mono">${ob.ro.toFixed(0)} / ${GEO.caps.outpost_hp} ${ob.ro_fc && ob.ro > 0 ? '<span class="tag def">🛡满控盾</span>' : ''}</span></div>
      <div class="bar-bg"><div class="bar-fg bar-r" style="width:${(ob.ro / GEO.caps.outpost_hp * 100).toFixed(1)}%"></div></div>
      <div class="row" style="margin-top:8px"><b>红方基地</b><span class="mono">${ob.rb.toFixed(0)} / ${GEO.caps.base_hp} ${ob.rb_open ? '<span class="tag mount">★开花</span>' : ''}</span></div>
      <div class="bar-bg"><div class="bar-fg ${ob.rb_open ? 'bar-g' : 'bar-r'}" style="width:${(ob.rb / GEO.caps.base_hp * 100).toFixed(1)}%"></div></div>
    </div>
    <div class="mini-card">
      <div class="row"><b>蓝方堡垒</b><small class="mono">${ob.bb_open ? '已开花' : (ft.b_prog > 0 ? `被占 ${ft.b_prog.toFixed(1)}/${GEO.caps.fort_capture_s}s` : fortUnlockTxt)}</small></div>
      <div class="bar-bg"><div class="bar-fg bar-g" style="width:${(ob.bb_open ? 100 : ft.b_prog / GEO.caps.fort_capture_s * 100).toFixed(1)}%"></div></div>
      <small class="mono" style="display:block;margin-top:5px">守卫: ${shortRobotName(ft.b_def)} · 堡垒备弹: ${ft.b_res}</small>
    </div>
    <div class="mini-card">
      <div class="row"><b>红方堡垒</b><small class="mono">${ob.rb_open ? '已开花' : (ft.r_prog > 0 ? `被占 ${ft.r_prog.toFixed(1)}/${GEO.caps.fort_capture_s}s` : fortUnlockTxt)}</small></div>
      <div class="bar-bg"><div class="bar-fg bar-g" style="width:${(ob.rb_open ? 100 : ft.r_prog / GEO.caps.fort_capture_s * 100).toFixed(1)}%"></div></div>
      <small class="mono" style="display:block;margin-top:5px">守卫: ${shortRobotName(ft.r_def)} · 堡垒备弹: ${ft.r_res}</small>
    </div>
    <div class="mini-card" style="font-size:12px">
      <b style="color:var(--blue)">蓝方能量机关</b>
      ${runeStr(rn.b_sp, rn.b_sa, rn.b_sr, rn.b_lt, rn.b_lp, rn.b_lr, rn.b_latk, rn.b_ldef, rn.b_lcl)}
    </div>
    <div class="mini-card" style="font-size:12px">
      <b style="color:var(--red)">红方能量机关</b>
      ${runeStr(rn.r_sp, rn.r_sa, rn.r_sr, rn.r_lt, rn.r_lp, rn.r_lr, rn.r_latk, rn.r_ldef, rn.r_lcl)}
    </div>
  `;

  // 8-Unit HP Grid
  const unitPairs = [
    'blue_sentry', 'red_sentry',
    'blue_hero_engineer', 'red_hero_engineer',
    'blue_standard', 'red_standard',
    'blue_standard_2', 'red_standard_2',
  ];
  $('unitGrid').innerHTML = unitPairs.map(rid => {
    const r = f.robots[rid];
    if (!r) return '';
    const isB = rid.startsWith('blue');
    const pct = Math.max(0, Math.min(100, r.hp / Math.max(1, r.mhp) * 100));
    let badge = '';
    if (!r.alive) {
      badge = r.resp_p > 0
        ? `<span class="tag resp">复活 ${Math.round(r.resp_p * 100)}%</span>`
        : '<span class="tag" style="color:var(--red)">阵亡</span>';
    } else {
      const tags = [];
      if (r.posture) {
        const pcls = r.posture === 'ATTACK' ? 'atk' : (r.posture === 'DEFENSE' ? 'def' : 'mov');
        tags.push(`<span class="tag ${pcls}">${r.posture}</span>`);
      } else if (r.phase) {
        const pcls = r.phase === 'COMBAT' ? 'combat' : (r.phase === 'MOUNTING' ? 'mount' : 'mine');
        tags.push(`<span class="tag ${pcls}">L${r.lvl} ${r.phase}</span>`);
      }
      if (r.invuln) tags.push('<span class="tag invuln">🛡无敌</span>');
      if (r.weak) tags.push('<span class="tag weak">[虚]</span>');
      badge = tags.join(' ');
    }
    const extra = r.heat !== undefined
      ? `弹药 ${r.ammo}/${r.mammo} · 热 ${r.heat.toFixed(0)}`
      : `弹药 ${r.ammo}/${r.mammo} · z=${r.z.toFixed(1)}m`;
    const barCls = (!r.alive && r.resp_p > 0) ? 'bar-c' : (isB ? 'bar-b' : 'bar-r');
    const barPct = (!r.alive && r.resp_p > 0) ? Math.min(100, r.resp_p * 100) : pct;
    return `<div class="unit-card ${r.alive ? '' : 'dead'}">
      <div class="unit-top">
        <b style="color:var(--${isB ? 'blue' : 'red'})">${ZH.robot[rid] || rid}</b>
        <span>${badge}</span>
      </div>
      <div class="bar-bg"><div class="bar-fg ${barCls}" style="width:${barPct.toFixed(1)}%"></div></div>
      <div class="unit-meta mono"><span>${r.hp.toFixed(0)}/${r.mhp.toFixed(0)}</span><span>${extra}</span></div>
    </div>`;
  }).join('');

  // Semantic Queue Panel
  $('qStatus').textContent = `预设:${DATA.preset} · gen=${f.q.gen} · ${f.q.status}`;
  $('queueList').innerHTML = f.q.items.map((it, idx) => {
    const stMap = { active: '▶ 执行中', next: '→ 下一预告', completed: '✓ 已完成', paused: 'Ⅱ 暂停', waiting: '待执行' };
    const semZh = `${ZH.tactic[it.tactic] || it.tactic} · ${ZH.priority[it.priority] || it.priority} · ${ZH.aggression[it.aggression] || it.aggression}`;
    return `<div class="task ${it.state}">
      <div class="task-main">
        <b>${idx + 1}. ${it.id}</b>
        <small>${semZh} <span class="mono">(${it.tactic}/${it.priority}/${it.aggression})</span></small>
      </div>
      <span class="badge">${stMap[it.state] || it.state}</span>
    </div>`;
  }).join('');

  highlightNearestEvent();
}

let cur = 0, playing = false, raf = 0, lastTs = 0, accumS = 0;
function render() {
  drawMap(cur);
  renderHUD(cur);
}

function pause() {
  playing = false;
  cancelAnimationFrame(raf);
  $('play').textContent = '▶ 播放';
}

$('seek').oninput = e => { pause(); cur = Number(e.target.value); render(); };
$('reset').onclick = () => { pause(); cur = 0; render(); };
$('prev').onclick = () => {
  pause();
  const prev = [...uniqueEventFrames].reverse().find(i => i < cur);
  if (prev !== undefined) { cur = prev; render(); }
};
$('next').onclick = () => {
  pause();
  const next = uniqueEventFrames.find(i => i > cur);
  if (next !== undefined) { cur = next; render(); }
};
$('play').onclick = () => {
  if (playing) return pause();
  if (cur >= frames.length - 1) cur = 0;
  playing = true;
  $('play').textContent = 'Ⅱ 暂停';
  lastTs = performance.now();
  accumS = 0;
  const stepDt = GEO.caps.decision_dt || 0.5;
  function loop(now) {
    const dt = (now - lastTs) / 1000 * Number($('speed').value);
    lastTs = now;
    accumS += dt;
    if (accumS >= stepDt) {
      const adv = Math.floor(accumS / stepDt);
      accumS -= adv * stepDt;
      cur = Math.min(frames.length - 1, cur + adv);
      render();
    }
    if (cur >= frames.length - 1) pause();
    else raf = requestAnimationFrame(loop);
  }
  raf = requestAnimationFrame(loop);
};

window.addEventListener('keydown', e => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  else if (e.code === 'ArrowLeft') { pause(); cur = Math.max(0, cur - 1); render(); }
  else if (e.code === 'ArrowRight') { pause(); cur = Math.min(frames.length - 1, cur + 1); render(); }
  else if (e.key === '[') $('prev').click();
  else if (e.key === ']') $('next').click();
  else if (e.code === 'Home') $('reset').click();
});

buildEventList();
render();
</script>
</body>
</html>
"""


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a self-contained RMUC 2027 V8/V9 realistic 2.5D CAD interactive HTML replay."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Blue sentry policy path (.ts.pt or .pt, default: outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt)",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="aggressive_miner_escort",
        help=(
            f"Red opponent: scripted {list(OPPONENT_STYLES)}, frozen {list(FROZEN_OPPONENT_CKPTS.keys())}, "
            "or any .pt/.ts.pt checkpoint path (default: aggressive_miner_escort)"
        ),
    )
    parser.add_argument(
        "--opp-label",
        type=str,
        default=None,
        help="Optional custom display label for the red opponent",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(PRESET_TACTIC_NAMES),
        default="central_control",
        help=f"Blue semantic preset queue (default: central_control; choices: {', '.join(PRESET_TACTIC_NAMES)})",
    )
    parser.add_argument(
        "--comms",
        type=str,
        choices=("auto", "on", "off"),
        default="on",
        help="Radar communications mode: on (100%%), off (0%%), or auto (80%% V8 default) (default: on)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=890003,
        help="Deterministic episode seed (default: 890003)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1200,
        help="Maximum 2 Hz decision steps to simulate (default: 1200)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_OUT_PATH),
        help="Output self-contained HTML file path",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional header title shown in the replay page",
    )
    parser.add_argument(
        "--v9-realistic",
        action="store_true",
        help="Enable full V9 realistic human-operator & complete rulebook simulation",
    )
    parser.add_argument(
        "--v10",
        action="store_true",
        help="Enable V10 IMCA-vs-Non-IMCA empirical calibration, radar info-wave & decoupled policy",
    )
    parser.add_argument(
        "--v11",
        action="store_true",
        help="Enable V11 IMCA (<20° slopes only, 188-dim situational obs, <20s invasion & survival reward)",
    )
    parser.add_argument(
        "--v12",
        action="store_true",
        help="Enable V12 IMCA (official Base Starting Zone spawn, strict weakened/OOC, 192->14 single-model Pre-Heal)",
    )
    parser.add_argument(
        "--v13",
        action="store_true",
        help="Enable V13 IMCA (Commit A/B aligned physics, chase & active push, 192->14)",
    )
    parser.add_argument(
        "--v13-1",
        dest="v13_1",
        action="store_true",
        help="Enable V13.1 IMCA (darts/outpost ballistics/solid corpses/5 opening presets, 192->14)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    model_path = _resolve_existing_path(args.model)
    payload = run_v8_replay(
        model_path=model_path,
        opponent_spec=args.opponent,
        opp_label_override=args.opp_label,
        preset=args.preset,
        comms_mode=args.comms,
        seed=args.seed,
        max_steps=args.max_steps,
        title=args.title,
        v9_realistic=args.v9_realistic or args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1,
        v10_imca=args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1,
        v11_tactical=args.v11 or args.v12 or args.v13 or args.v13_1,
        v12_preheal=args.v12 or args.v13 or args.v13_1,
        v13_aligned=args.v13 or args.v13_1,
        v13_1_openings=args.v13_1,
    )
    safe_title = payload["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_json = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = HTML_TEMPLATE.replace("__PAGE_TITLE__", safe_title).replace("__REPLAY_JSON__", safe_json)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    win = payload["winner"]
    ver_tag = "V9" if args.v9_realistic else "V8"
    print(
        f"Exported {ver_tag} replay HTML -> {out_path} "
        f"({len(payload['frames'])} frames, {len(payload['events'])} events, "
        f"duration={payload['duration_s']:.1f}s, {win['winner_label']} [{win['tier']}], "
        f"cmd_acc={payload['cmd_acc']:.1%}, viol={payload['violations']}, "
        f"size={out_path.stat().st_size / 1024:.1f} KiB)"
    )


if __name__ == "__main__":
    main()

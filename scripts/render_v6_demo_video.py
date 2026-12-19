"""Render a 1080p 25fps real-time demonstration MP4 of RMUC 2027 V6 Semantic-Queue Hierarchical RL.

Visualizes:
  - Real 2.5D CAD elevation & obstacle map (ArenaMap25D)
  - Dual infantry + opening small power rune channeling & 45s 25% defense buff
  - 6.5m uniform range + 90% sentry target lock + real hit rays
  - Radar SemanticQueue (current active item + next preview + dynamic event insertions)
  - Model hybrid output: tactical action + continuous (dx, dy) offset -> shielded goal_xy_m
"""
from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rmuc2027_sim.deploy_adapter import (
    NUM_ACTIONS,
    OBS_DIM as BASE_OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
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
from scripts.train_v6_semantic import (
    DEFAULT_SEED_A_CKPT,
    DEFAULT_SEED_B_CKPT,
    DEFAULT_V3_CKPT,
    DEFAULT_V4_CKPT,
    DEFAULT_V5_CKPT,
    make_policy_opponent_99,
    make_policy_opponent_hybrid,
)
from scripts.train_v7_semantic import DEFAULT_V6_CKPT

DEFAULT_V7_CKPT = ROOT / "outputs/v7_semantic_main/best_model.pt"
DEFAULT_FFMPEG = (
    "/home/zwz666/Documents/Codex/2026-12-11/codex-threads-01a25a0a-f3f5-74c3-8040/"
    "work/replay_deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
)
DEFAULT_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

PRESET_ZH = {
    "central_control": "稳健控图",
    "rush_outpost": "强拆前哨",
    "defend_counter": "防守反击",
    "anti_heavy": "针对重装",
    "blitz_base": "暴力炸鱼",
}
PHASE_ZH = {
    "mining": "采矿",
    "mounting_barrel": "装管",
    "combat": "42mm",
}
NAMED_OPPONENTS: Dict[str, Tuple[Path, str]] = {
    "v2_seedA": (DEFAULT_SEED_A_CKPT, "V2 SeedA 冻结冠军"),
    "v2_seedB": (DEFAULT_SEED_B_CKPT, "V2 SeedB 冻结冠军"),
    "v3_best": (DEFAULT_V3_CKPT, "V3 冻结冠军"),
    "v4_best": (DEFAULT_V4_CKPT, "V4 冻结冠军"),
    "v5_best": (DEFAULT_V5_CKPT, "V5 冻结冠军"),
    "v6_best": (DEFAULT_V6_CKPT, "V6 冻结冠军"),
    "v7_best": (DEFAULT_V7_CKPT, "V7 冻结冠军"),
    "v8_best": (ROOT / "outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt", "V8 当前冠军"),
}

TACTIC_ZH = {
    "push": "推进抢点",
    "engage": "积极交战",
    "support": "支援掩护",
    "hold": "守点卡位",
    "patrol": "常规巡逻",
    "retreat": "撤退补给",
    "regroup": "重整待命",
}
PRIORITY_ZH = {
    "central_buff": "中央高地",
    "outpost": "前哨站",
    "base": "基地",
    "robots": "敌方单位",
    "heavy_disrupt": "干扰重装",
}
AGGRESSION_ZH = {
    "defensive": "保守",
    "balanced": "均衡",
    "aggressive": "激进",
}
ACTION_ZH = {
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


def find_ffmpeg(explicit: Optional[str] = None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    if Path(DEFAULT_FFMPEG).exists():
        return DEFAULT_FFMPEG
    raise RuntimeError("No ffmpeg executable found")


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        DEFAULT_FONT,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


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


def _decide_outcome(env: RMUC2027SentryEnv) -> int:
    """Exact RMUC 2027 §5.8 win rule: +1 Blue win, -1 Red win, 0 exact draw."""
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
    return _decide_outcome(env) > 0


def _short_robot_zh(rid: Optional[str]) -> str:
    if not rid:
        return "无"
    return (
        rid.replace("blue_", "蓝")
        .replace("red_", "红")
        .replace("sentry", "哨兵")
        .replace("hero_engineer", "重装")
        .replace("standard_2", "步2")
        .replace("standard", "步1")
    )


def _load_policy_opponent(path: Path) -> Tuple[Callable[[Dict[str, Any]], Any], bool]:
    """Load a .pt or .ts.pt opponent model, auto-detecting 99-dim vs 131-dim hybrid."""
    if not path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {path}")

    # Try TorchScript first (.ts.pt or traced .pt)
    try:
        ts_mod = torch.jit.load(str(path), map_location="cpu")
        ts_mod.eval()
        # Probe 131-dim semantic model first
        try:
            with torch.inference_mode():
                probe131 = ts_mod(torch.zeros((1, SEMANTIC_POLICY_OBS_DIM), dtype=torch.float32))
            is_hybrid_out = (
                (isinstance(probe131, torch.Tensor) and probe131.shape[-1] == NUM_ACTIONS + 2)
                or (isinstance(probe131, tuple) and len(probe131) >= 2)
            )
            if is_hybrid_out:
                @torch.inference_mode()
                def _ts_hybrid(state: Dict[str, Any]) -> Tuple[int, float, float]:
                    obs = np.asarray(state["enemy_obs"], dtype=np.float32)
                    out = ts_mod(torch.from_numpy(obs).unsqueeze(0))
                    if isinstance(out, tuple):
                        logits, off = out[0], out[1]
                        act_id = int(torch.argmax(logits, dim=-1).item())
                        dx_n = float(torch.clamp(off[0, 0], -1.0, 1.0).item())
                        dy_n = float(torch.clamp(off[0, 1], -1.0, 1.0).item())
                        return act_id, dx_n, dy_n
                    act_id = int(torch.argmax(out[:, :NUM_ACTIONS], dim=-1).item())
                    dx_n = float(torch.clamp(out[0, NUM_ACTIONS], -1.0, 1.0).item())
                    dy_n = float(torch.clamp(out[0, NUM_ACTIONS + 1], -1.0, 1.0).item())
                    return act_id, dx_n, dy_n

                return _ts_hybrid, True

            @torch.inference_mode()
            def _ts_131_discrete(state: Dict[str, Any]) -> int:
                obs = np.asarray(state["enemy_obs"], dtype=np.float32)
                out = ts_mod(torch.from_numpy(obs).unsqueeze(0))
                logits = out[0] if isinstance(out, tuple) else out
                return int(torch.argmax(logits, dim=-1).item())

            return _ts_131_discrete, True
        except Exception:
            with torch.inference_mode():
                _ = ts_mod(torch.zeros((1, BASE_OBS_DIM), dtype=torch.float32))

            @torch.inference_mode()
            def _ts_99(state: Dict[str, Any]) -> int:
                obs = np.asarray(state["enemy_obs"][:BASE_OBS_DIM], dtype=np.float32)
                out = ts_mod(torch.from_numpy(obs).unsqueeze(0))
                logits = out[0] if isinstance(out, tuple) else out
                return int(torch.argmax(logits, dim=-1).item())

            return _ts_99, False
    except Exception:
        pass

    # Standard PyTorch state_dict checkpoint (.pt)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if not isinstance(sd, dict):
        raise ValueError(f"Unsupported opponent checkpoint format: {path}")
    in_dim = int(sd["net.0.weight"].shape[1]) if "net.0.weight" in sd else BASE_OBS_DIM
    if "goal_head.weight" in sd and "posture_head.weight" in sd:
        from rmuc2027_sim.deploy_adapter import (
            DecoupledSemanticActorCritic,
            V11_POLICY_OBS_DIM,
            V12PreHealActorCritic,
            V12_POLICY_OBS_DIM,
        )
        hid = int(sd["net.0.weight"].shape[0])
        if "heal_head.weight" in sd or in_dim == V12_POLICY_OBS_DIM:
            net_v12 = V12PreHealActorCritic(obs_dim=in_dim, hidden=hid)
            net_v12.load_state_dict(sd)
            net_v12.eval()

            _prev_opp_goal: List[Optional[int]] = [None]

            @torch.inference_mode()
            def _v12_opp(state: Dict[str, Any]) -> Tuple[int, int, float, float, float]:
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

            return _v12_opp, True
        net_dec = DecoupledSemanticActorCritic(obs_dim=in_dim, hidden=hid)
        net_dec.load_state_dict(sd)
        net_dec.eval()
        obs_key = "enemy_obs_v11" if in_dim == V11_POLICY_OBS_DIM else "enemy_obs_v10"

        @torch.inference_mode()
        def _decoupled_opp(state: Dict[str, Any]) -> Tuple[int, int, float, float]:
            obs = np.asarray(state[obs_key], dtype=np.float32)
            gl, pl, om, _ = net_dec(torch.from_numpy(obs).unsqueeze(0))
            return (
                int(torch.argmax(gl, dim=-1).item()),
                int(torch.argmax(pl, dim=-1).item()),
                float(torch.clamp(om[0, 0], -1.0, 1.0).item()),
                float(torch.clamp(om[0, 1], -1.0, 1.0).item()),
            )

        return _decoupled_opp, True
    if "offset_head.weight" in sd or in_dim == SEMANTIC_POLICY_OBS_DIM:
        return make_policy_opponent_hybrid(sd, deterministic=True), True
    return make_policy_opponent_99(sd, deterministic=True), False


def resolve_opponent(
    opponent_spec: str,
    opp_label_override: Optional[str] = None,
) -> Tuple[Callable[[Dict[str, Any]], Any], str, bool]:
    """Resolve scripted style, frozen champion name, or arbitrary .pt/.ts.pt path."""
    if opponent_spec in NAMED_OPPONENTS:
        ckpt_path, default_lbl = NAMED_OPPONENTS[opponent_spec]
        opp_fn, is_hybrid = _load_policy_opponent(ckpt_path)
        return opp_fn, (opp_label_override or default_lbl), is_hybrid
    if opponent_spec in OPPONENT_STYLES:
        return make_opponent(opponent_spec), (opp_label_override or f"脚本 ({opponent_spec})"), False
    cand = Path(opponent_spec)
    if not cand.exists() and (ROOT / opponent_spec).exists():
        cand = ROOT / opponent_spec
    if cand.exists() and cand.is_file():
        opp_fn, is_hybrid = _load_policy_opponent(cand)
        return opp_fn, (opp_label_override or f"模型 ({cand.stem})"), is_hybrid
    raise ValueError(
        f"Unknown opponent {opponent_spec!r}: expected one of {list(OPPONENT_STYLES)}, "
        f"{list(NAMED_OPPONENTS)}, or an existing .pt / .ts.pt model path."
    )


def render_demo(
    model_path: str,
    opponent_spec: str,
    seed: int,
    out_mp4: Path,
    preview_dir: Path,
    ffmpeg: str,
    fps: int = 25,
    v8_physics: bool = False,
    v9_realistic: bool = False,
    v10_imca: bool = False,
    v11_tactical: bool = False,
    v12_preheal: bool = False,
    v13_aligned: bool = False,
    v13_1_openings: bool = False,
    speed: int = 1,
    preset: str = "central_control",
    comms: str = "auto",
    title: Optional[str] = None,
    opp_label: Optional[str] = None,
) -> Dict[str, Any]:
    if preset not in PRESET_TACTIC_NAMES:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {PRESET_TACTIC_NAMES}.")
    if comms not in ("auto", "on", "off"):
        raise ValueError(f"Unknown comms mode {comms!r}. Expected 'auto', 'on', or 'off'.")
    if v13_aligned:
        v12_preheal = True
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
    if v9_realistic:
        v8_physics = True

    arena = load_default_arena()
    assert isinstance(arena, ArenaMap25D)
    if v13_1_openings:
        v13_1_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v13_1_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v13_1_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v13_1_imca_openings(**v13_1_overrides)
    elif v13_aligned:
        v13_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v13_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v13_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v13_imca_aligned(**v13_overrides)
    elif v12_preheal:
        v12_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v12_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v12_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v12_imca_preheal(**v12_overrides)
    elif v11_tactical:
        v11_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v11_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v11_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v11_imca_tactical(**v11_overrides)
    elif v10_imca:
        v10_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v10_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v10_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v10_imca_selfplay(**v10_overrides)
    elif v9_realistic:
        v9_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v9_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v9_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v9_realistic(**v9_overrides)
    elif v8_physics:
        v8_overrides: Dict[str, Any] = {"domain_randomization": False}
        if comms == "on":
            v8_overrides["radar_comms_probability"] = 1.0
        elif comms == "off":
            v8_overrides["radar_comms_probability"] = 0.0
        cfg = MatchConfig.v8_realistic(**v8_overrides)
    else:
        v6_kwargs: Dict[str, Any] = dict(
            domain_randomization=False,
            enable_second_infantry=True,
            opening_rune_probability=0.90,
            enable_semantic_queue=True,
        )
        if comms == "off":
            v6_kwargs["enable_comms_dropout"] = True
            v6_kwargs["radar_comms_probability"] = 0.0
        elif comms == "on":
            v6_kwargs["enable_comms_dropout"] = False
            v6_kwargs["radar_comms_probability"] = 1.0
        cfg = MatchConfig(**v6_kwargs)

    opp_fn, resolved_opp_label, opp_is_hybrid = resolve_opponent(opponent_spec, opp_label_override=opp_label)

    env = RMUC2027SentryEnv(arena=arena, config=cfg, opponent_policy=opp_fn, seed=seed)
    arena = env.arena  # Use env's arena (includes central obstacle LOS height fix when v8_physics=True)
    assert isinstance(arena, ArenaMap25D)
    adapter = SentryPolicyAdapter(model_path, team="blue", arena=arena, config=cfg, obs_dim=None if v10_imca else SEMANTIC_POLICY_OBS_DIM)

    # Set semantic queues for Blue (and Red when opponent is a 131-dim hybrid/semantic model)
    env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
    if opp_is_hybrid:
        env.set_semantic_queue("red", build_preset_queue(preset, team="red"))

    # Record every physics substep (25 Hz) by wrapping _physics_substep
    frames: List[Dict[str, Any]] = []
    event_log: List[Tuple[float, str]] = []
    recent_shots: List[Dict[str, Any]] = []

    orig_substep = env._physics_substep

    cur_decision: Dict[str, Any] = {
        "action_name": "INIT",
        "offset": (0.0, 0.0),
        "aligned": True,
        "cmd_acc": 1.0,
    }

    def snapshot_frame(hits: List[Dict[str, Any]]) -> None:
        snap = env.get_semantic_queue_snapshot("blue") or {}
        frames.append(
            {
                "t": float(env.match_time_s),
                "robots": {
                    rid: {
                        "x": float(r.x),
                        "y": float(r.y),
                        "z": float(r.z),
                        "hp": float(r.hp),
                        "max_hp": float(r.max_hp),
                        "ammo": int(r.ammo),
                        "max_ammo": int(r.max_ammo),
                        "phase": r.phase.value,
                        "leg": str(getattr(r, "mining_shuttle_leg", "")),
                        "alive": bool(r.alive),
                        "posture": r.posture.name.lower(),
                        "locked": r.locked_target_id,
                        "fire_block": r.fire_block_reason,
                        "weakened": bool(r.weakened),
                        "respawn_pct": (
                            min(1.0, float(r.respawn_progress_s) / max(1.0, float(r.respawn_required_s)))
                            if (not r.alive and r.respawn_required_s > 0.0)
                            else 0.0
                        ),
                        "invuln": bool(env._is_robot_invulnerable(r)),
                        "spin": bool(getattr(r, "is_spinning", False)),
                        "level": int(getattr(r, "level", 1)),
                        "leap_def": float(r.terrain_leap_def_buff) if r.terrain_leap_def_remaining_s > 0.0 else 0.0,
                        "leap_cool": float(r.terrain_leap_cool_mult) if r.terrain_leap_cool_remaining_s > 0.0 else 1.0,
                    }
                    for rid, r in env.robots.items()
                },
                "blue_goal": tuple(env.robots["blue_sentry"].target_xy),
                "red_goal": tuple(env.robots["red_sentry"].target_xy),
                "action_name": cur_decision["action_name"],
                "offset": cur_decision["offset"],
                "aligned": cur_decision["aligned"],
                "cmd_acc": cur_decision["cmd_acc"],
                "snap": snap,
                "next_ctx": env.semantic_directors["blue"].queue.next_context(),
                "next_id": env.semantic_directors["blue"].queue.next_item_id(),
                "b_ctrl": float(env.blue_control_score),
                "r_ctrl": float(env.red_control_score),
                "b_base": float(env.blue_base_hp),
                "r_base": float(env.red_base_hp),
                "b_outpost": float(env.blue_outpost_hp),
                "r_outpost": float(env.red_outpost_hp),
                "b_outpost_owner": str(env.position_owner.get("blue_outpost_pos") or "blue"),
                "r_outpost_owner": str(env.position_owner.get("red_outpost_pos") or "red"),
                "b_outpost_full": bool(env.position_full_control.get("blue_outpost_pos", False)),
                "r_outpost_full": bool(env.position_full_control.get("red_outpost_pos", False)),
                "b_rune_prog": float(env.rune_channel_progress_s["blue"]),
                "r_rune_prog": float(env.rune_channel_progress_s["red"]),
                "b_rune_rem": float(env.rune_buff_remaining_s["blue"]),
                "r_rune_rem": float(env.rune_buff_remaining_s["red"]),
                "b_rune_act": bool(env.rune_activated["blue"]),
                "r_rune_act": bool(env.rune_activated["red"]),
                "b_lrune_rem": float(env.large_rune_buff_remaining_s["blue"]),
                "r_lrune_rem": float(env.large_rune_buff_remaining_s["red"]),
                "b_lrune_atk": float(env.large_rune_atk_mult["blue"]),
                "r_lrune_atk": float(env.large_rune_atk_mult["red"]),
                "b_base_open": bool(env.base_armor_open["blue"]),
                "r_base_open": bool(env.base_armor_open["red"]),
                "b_fort_prog": float(env.fortress_attack_progress_s["blue"]),
                "r_fort_prog": float(env.fortress_attack_progress_s["red"]),
                "b_fort_def": env.fortress_defender_id["blue"],
                "r_fort_def": env.fortress_defender_id["red"],
                "b_fort_ammo": int(env.fortress_reserve_ammo["blue"]),
                "r_fort_ammo": int(env.fortress_reserve_ammo["red"]),
                "b_comms": bool(env.team_has_radar_comms["blue"]),
                "b_lob": bool(env.team_heavy_lob_enabled["blue"]),
                "r_lob": bool(env.team_heavy_lob_enabled["red"]),
                "b_lob_idx": int(env.team_heavy_lob_spot_idx["blue"]),
                "r_lob_idx": int(env.team_heavy_lob_spot_idx["red"]),
                "b_gold": float(env.team_gold["blue"]),
                "r_gold": float(env.team_gold["red"]),
                "b_gold_rate": float(env.team_assembly_gold_per_10s["blue"]),
                "r_gold_rate": float(env.team_assembly_gold_per_10s["red"]),
                "b_17mm": int(env.team_17mm_bought["blue"]),
                "r_17mm": int(env.team_17mm_bought["red"]),
                "b_42mm": int(env.team_42mm_bought["blue"]),
                "r_42mm": int(env.team_42mm_bought["red"]),
                "b_asm": int(env.robots["blue_hero_engineer"].assembly_level),
                "r_asm": int(env.robots["red_hero_engineer"].assembly_level),
                "b_blind": float(env.team_dart_blind_remaining_s.get("blue", 0.0)),
                "r_blind": float(env.team_dart_blind_remaining_s.get("red", 0.0)),
                "b_arch": str(env.team_npc_archetype.get("blue", "legacy_script")),
                "r_arch": str(env.team_npc_archetype.get("red", "legacy_script")),
                "viol": int(env.restricted_zone_violations),
                "hits": hits,
                "events": list(event_log[-6:]),
            }
        )

    def wrapped_substep(dt: float) -> None:
        pre_hp = {rid: r.hp for rid, r in env.robots.items()}
        pre_alive = {rid: bool(r.alive) for rid, r in env.robots.items()}
        pre_dart_n = len(env.dart_events)
        pre_outpost_b, pre_outpost_r = env.blue_outpost_hp, env.red_outpost_hp
        pre_base_b, pre_base_r = env.blue_base_hp, env.red_base_hp
        pre_rune_b = env.rune_activated["blue"]
        pre_rune_r = env.rune_activated["red"]
        pre_lrune_b = env.large_rune_buff_remaining_s["blue"] > 0.0
        pre_lrune_r = env.large_rune_buff_remaining_s["red"] > 0.0
        pre_open_b = env.base_armor_open["blue"]
        pre_open_r = env.base_armor_open["red"]
        pre_asm_b = int(env.robots["blue_hero_engineer"].assembly_level)
        pre_asm_r = int(env.robots["red_hero_engineer"].assembly_level)
        pre_phase_b = env.robots["blue_hero_engineer"].phase
        pre_phase_r = env.robots["red_hero_engineer"].phase
        pre_can_lob = {
            t: env.can_heavy_lob_enemy_base(env.robots[f"{t}_hero_engineer"])
            for t in ("blue", "red")
        }
        pre_he_cd = {
            t: float(env.robots[f"{t}_hero_engineer"].fire_cooldown_s)
            for t in ("blue", "red")
        }
        orig_substep(dt)
        hits = []
        # Consume authoritative hit events emitted directly by RMUC2027SentryEnv (no nearest-robot guessing!)
        for ev in getattr(env, "last_substep_hit_events", ()):
            kind = str(ev.get("kind", "robot"))
            ev_team = str(ev.get("team", "blue"))
            ray_team = (
                "lob"
                if kind == "lob"
                else ("dart" if kind == "dart" else ("outpost" if kind in ("outpost", "base") else ev_team))
            )
            hits.append(
                {
                    "from": ev["from"],
                    "to": ev["to"],
                    "team": ray_team,
                    "dmg": float(ev.get("dmg", 0.0)),
                    "shooter_id": ev.get("shooter_id", ""),
                    "kind": kind,
                }
            )
        for target_team, pre_ohp, cur_ohp in (
            ("blue", pre_outpost_b, env.blue_outpost_hp),
            ("red", pre_outpost_r, env.red_outpost_hp),
        ):
            if pre_ohp > 0.0 and cur_ohp <= 0.0:
                event_log.append((env.match_time_s, f"击毁：{'蓝方' if target_team == 'blue' else '红方'}前哨站被摧毁！"))
        for target_team, pre_bhp, cur_bhp in (
            ("blue", pre_base_b, env.blue_base_hp),
            ("red", pre_base_r, env.red_base_hp),
        ):
            if pre_bhp > 0.0 and cur_bhp <= 0.0:
                event_log.append((env.match_time_s, f"击毁：{'蓝方' if target_team == 'blue' else '红方'}基地被摧毁！"))
        for rid, r in env.robots.items():
            if pre_hp[rid] > 0.0 and not r.alive:
                label = rid.replace("blue_", "蓝").replace("red_", "红").replace("sentry", "哨兵").replace("hero_engineer", "重装").replace("standard_2", "2号步兵").replace("standard", "1号步兵")
                event_log.append((env.match_time_s, f"击毁：{label} 阵亡"))
            if (not pre_alive[rid]) and r.alive:
                label = rid.replace("blue_", "蓝").replace("red_", "红").replace("sentry", "哨兵").replace("hero_engineer", "重装").replace("standard_2", "2号步兵").replace("standard", "1号步兵")
                event_log.append((env.match_time_s, f"复活：{label} 读条完成(虚弱返补给)"))
        if len(env.dart_events) > pre_dart_n:
            for dev in env.dart_events[pre_dart_n:]:
                victim_zh = "蓝方" if dev.get("victim") == "blue" else "红方"
                blind_s = float(dev.get("blind_s", 0.0))
                target_kind = str(dev.get("target_kind", "unknown"))
                event_log.append((env.match_time_s, f"⚡ 飞镖命中：{victim_zh}致盲 {blind_s:.0f}s ({target_kind})"))
        if env.robots["blue_hero_engineer"].assembly_level > pre_asm_b:
            event_log.append((env.match_time_s, f"蓝重装升至 L{env.robots['blue_hero_engineer'].assembly_level}"))
        if env.robots["red_hero_engineer"].assembly_level > pre_asm_r:
            event_log.append((env.match_time_s, f"红重装升至 L{env.robots['red_hero_engineer'].assembly_level}"))
        if pre_phase_b != HeroEngineerPhase.COMBAT and env.robots["blue_hero_engineer"].phase == HeroEngineerPhase.COMBAT:
            event_log.append((env.match_time_s, "蓝重装进入42mm作战阶段"))
        if pre_phase_r != HeroEngineerPhase.COMBAT and env.robots["red_hero_engineer"].phase == HeroEngineerPhase.COMBAT:
            event_log.append((env.match_time_s, "红重装进入42mm作战阶段"))
        if not pre_rune_b and env.rune_activated["blue"]:
            event_log.append((env.match_time_s, "蓝方激活小能量机关 (+25%防御/45s)"))
        if not pre_rune_r and env.rune_activated["red"]:
            event_log.append((env.match_time_s, "红方激活小能量机关 (+25%防御/45s)"))
        if not pre_lrune_b and env.large_rune_buff_remaining_s["blue"] > 0.0:
            event_log.append((env.match_time_s, f"蓝方激活大能量机关 ({env.large_rune_atk_mult['blue']*100:.0f}%攻/+{env.large_rune_def_buff['blue']*100:.0f}%防)"))
        if not pre_lrune_r and env.large_rune_buff_remaining_s["red"] > 0.0:
            event_log.append((env.match_time_s, f"红方激活大能量机关 ({env.large_rune_atk_mult['red']*100:.0f}%攻/+{env.large_rune_def_buff['red']*100:.0f}%防)"))
        if not pre_open_b and env.base_armor_open["blue"]:
            event_log.append((env.match_time_s, "警告：红方占领蓝堡垒10s → 蓝方基地开花！"))
        if not pre_open_r and env.base_armor_open["red"]:
            event_log.append((env.match_time_s, "突破：蓝方占领红堡垒10s → 红方基地开花！"))
        snapshot_frame(hits)

    env._physics_substep = wrapped_substep  # type: ignore[method-assign]

    # Clear path caches on both nav arenas before reset when v8_physics=True for exact reproducibility
    if v8_physics:
        for _nav_a in (env.arena, getattr(env, "_heavy_nav_arena", None)):
            if _nav_a is not None:
                _nav_a.__dict__.pop("_sentry_path_cache", None)
                _nav_a.__dict__.pop("_rmuc_astar_bucket_cache", None)

    obs, info = env.reset(seed=seed)
    last_item = info.get("semantic_item_id")
    event_log.append((0.0, f"开局任务：{last_item}"))
    snapshot_frame([])

    aligned_cnt = 0
    total_cnt = 0
    won_blue = False
    winner = ""
    prev_v12_goal: Optional[int] = None
    while True:
        if getattr(adapter, "is_v12_preheal", False):
            act_id, posture_id, (dx_n, dy_n), h_req = adapter.predict_v12_action(
                obs, prev_goal=prev_v12_goal, goal_hysteresis_margin=0.30
            )
            prev_v12_goal = act_id
            step_act: Any = (act_id, posture_id, dx_n, dy_n, 1.0 if h_req else 0.0)
        elif adapter.is_decoupled_v10:
            act_id, posture_id, (dx_n, dy_n) = adapter.predict_v10_action(obs)
            step_act = (act_id, posture_id, dx_n, dy_n)
        else:
            act_id, (dx_n, dy_n) = adapter.predict_action_and_offset(obs)
            step_act = (act_id, dx_n, dy_n)
        cur_decision["action_name"] = TacticalAction(act_id).name
        cur_decision["offset"] = (dx_n, dy_n)
        pre_ctx = env.current_semantic_context.get("blue")
        cur_decision["aligned"] = bool(env._semantic_alignment_reward(act_id, pre_ctx) > 0.0)
        obs, _, term, trunc, info = env.step(step_act)
        total_cnt += 1
        aligned = bool(info.get("semantic_aligned", False))
        aligned_cnt += int(aligned)
        cur_decision["aligned"] = aligned
        cur_decision["cmd_acc"] = aligned_cnt / max(1, total_cnt)
        cur_item = info.get("semantic_item_id")
        if cur_item != last_item:
            ctx = info.get("semantic_context") or {}
            zh = f"{TACTIC_ZH.get(ctx.get('tactic',''), '')}/{PRIORITY_ZH.get(ctx.get('priority',''), '')}"
            event_log.append((env.match_time_s, f"队列切换 → {zh}"))
            last_item = cur_item
        if term or trunc:
            outcome = _decide_outcome(env)
            won_blue = outcome > 0
            if outcome > 0:
                winner = "蓝方 V13.1 获胜" if v13_1_openings else ("蓝方 V13 获胜" if v13_aligned else ("蓝方 V12 获胜" if v12_preheal else ("蓝方 V11 获胜" if v11_tactical else ("蓝方 V10 获胜" if v10_imca else ("蓝方 V9 获胜" if v9_realistic else ("蓝方 V8 获胜" if v8_physics else "蓝方 V6 获胜"))))))
            elif outcome < 0:
                winner = "红方获胜"
            else:
                winner = "双方平局"
            event_log.append((env.match_time_s, f"终局：{winner}"))
            # Append 2.0s hold frames at end
            for _ in range(fps * 2):
                snapshot_frame([])
            break

    # Canvas geometry (1920x1080)
    W, H = 1920, 1080
    MAP_X, MAP_Y, MAP_W, MAP_H = 24, 96, 1280, 686  # aspect ~ 28:15
    bg_map = build_arena_bg(arena, MAP_W, MAP_H)

    x_min, x_max = arena.x_min, arena.x_max
    y_min, y_max = arena.y_min, arena.y_max
    scale_x = MAP_W / (x_max - x_min)
    scale_y = MAP_H / (y_max - y_min)

    def to_map_px(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round((wx - x_min) * scale_x))
        py = MAP_H - int(round((wy - y_min) * scale_y))
        return px, py

    f_title = load_font(28)
    f_h2 = load_font(21)
    f_body = load_font(17)
    f_small = load_font(14)
    f_clock = load_font(34)

    rune_pt_b = env._opening_rune_point("blue")
    rune_pt_r = env._opening_rune_point("red")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        "-threads",
        "2",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    blue_trail: deque[Tuple[int, int]] = deque(maxlen=65)
    red_trail: deque[Tuple[int, int]] = deque(maxlen=65)
    active_rays: List[Tuple[int, Dict[str, Any]]] = []  # (ttl_frames, hit)

    if speed > 1:
        # Subsample frames while preserving all hit rays into the kept frame
        sampled: List[Dict[str, Any]] = []
        acc_hits: List[Dict[str, Any]] = []
        for idx_f, fr in enumerate(frames):
            acc_hits.extend(fr["hits"])
            if idx_f % speed == 0 or idx_f == len(frames) - 1:
                fr_copy = dict(fr)
                fr_copy["hits"] = acc_hits
                sampled.append(fr_copy)
                acc_hits = []
        frames = sampled

    preview_indices = {
        int(len(frames) * frac): f"frame_{idx}.png"
        for idx, frac in enumerate((0.02, 0.25, 0.55, 0.85, 0.98))
    }

    for fi, fr in enumerate(frames):
        canvas = Image.new("RGB", (W, H), (14, 20, 27))
        map_layer = bg_map.copy()
        mdraw = ImageDraw.Draw(map_layer)
        draw = ImageDraw.Draw(canvas)

        # Header bar
        draw.rectangle([0, 0, W, 80], fill=(20, 29, 39))
        draw.line([0, 80, W, 80], fill=(44, 60, 76), width=2)
        default_title = (
            "RMUC 2027 V9 拟人全规则演示 · 复活/飞镖致盲/R57装配禁区/效用AI"
            if v9_realistic
            else (
                "RMUC 2027 V8 冠军策略演示 · 语义队列 → 混合点位控制 → 完整真实物理与经济规则"
                if v8_physics
                else "RMUC 2027 哨兵 V6 分层决策演示 · 雷达语义队列 → RL 模型 → 点位控制"
            )
        )
        title_str = title if title else default_title
        draw.text((24, 16), title_str, fill=(235, 244, 252), font=f_title)
        preset_zh = PRESET_ZH.get(preset, preset)
        arch_suffix = f" · AI:{fr['b_arch']}/{fr['r_arch']}" if v9_realistic else ""
        sub_str = (
            f"蓝方: {Path(model_path).stem}  vs  红方: {resolved_opp_label}  |  战术:{preset_zh} · 通信:{'有雷达' if fr['b_comms'] else '无通信(6.5m本地)'} · 吊射:{'B'+str(fr['b_lob_idx']+1) if fr['b_lob'] else '前线'}/{'R'+str(fr['r_lob_idx']+1) if fr['r_lob'] else '前线'}{arch_suffix} · 种子 {seed}"
            if v8_physics
            else f"蓝方: V6 语义分层模型 (131维+点位偏移)   vs   红方: {resolved_opp_label}   |   战术:{preset_zh} · 双步兵 · 开局打符 · 6.5m统一射程 · 种子 {seed}"
        )
        draw.text((24, 52), sub_str, fill=(148, 174, 198), font=f_small)
        mm = int(fr["t"] // 60)
        ss = fr["t"] % 60.0
        draw.text((1560, 20), f"{mm:02d}:{ss:05.2f}", fill=(92, 225, 184), font=f_clock)
        draw.text((1740, 22), f"听指挥 {fr['cmd_acc']*100:4.1f}%", fill=(92, 225, 184), font=f_body)
        draw.text((1740, 48), f"禁区违规: {fr['viol']}", fill=(160, 185, 205), font=f_small)

        # Tunnel zones & V8 3-step stairs + heavy lob spots on clipped map layer
        for tx0, tx1, ty0, ty1 in TUNNEL_BOUNDS:
            p0 = to_map_px(tx0, ty1)
            p1 = to_map_px(tx1, ty0)
            mdraw.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(210, 165, 70), width=1)
        if v8_physics:
            for sx0, sx1, sy0, sy1 in HEAVY_STAIRS_BOUNDS:
                p0 = to_map_px(sx0, sy1)
                p1 = to_map_px(sx1, sy0)
                mdraw.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(255, 215, 75), width=2)
            for team_l, prefix, col_l in (("blue", "B", (105, 195, 255)), ("red", "R", (255, 125, 125))):
                for idx_l, pt_l in enumerate(_heavy_lob_spots(env.arena, team_l)):
                    lx, ly = to_map_px(*pt_l)
                    mdraw.ellipse([lx - 9, ly - 9, lx + 9, ly + 9], outline=(245, 215, 75), width=2)
                    mdraw.text((lx + 11, ly - 8), f"{prefix}{idx_l+1}", fill=col_l, font=f_small)
        if v9_realistic:
            for cs_i, (sx0, sx1, sy0, sy1) in enumerate(CENTRAL_STAIRS_BOUNDS):
                p0 = to_map_px(sx0, sy1)
                p1 = to_map_px(sx1, sy0)
                mdraw.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(92, 225, 184), width=2)
                # Draw subtle 2-step tread tick line in the middle
                mid_x = (p0[0] + p1[0]) // 2
                mdraw.line([(mid_x, p0[1] + 2), (mid_x, p1[1] - 2)], fill=(92, 225, 184), width=1)
                s_tag = "红二级台阶" if cs_i == 0 else "蓝二级台阶"
                tw_s = int(mdraw.textlength(s_tag, font=f_small))
                mdraw.text(((p0[0] + p1[0] - tw_s) // 2, p0[1] - 15), s_tag, fill=(130, 232, 200), font=f_small)
            for os_i, (sx0, sx1, sy0, sy1) in enumerate(ONE_STEP_STAIRS_BOUNDS):
                p0 = to_map_px(sx0, sy1)
                p1 = to_map_px(sx1, sy0)
                mdraw.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(110, 220, 255), width=2)
                s_tag = "红一级台阶" if os_i == 0 else "蓝一级台阶"
                tw_s = int(mdraw.textlength(s_tag, font=f_small))
                ly_s = p1[1] + 2 if os_i == 0 else p0[1] - 15
                mdraw.text(((p0[0] + p1[0] - tw_s) // 2, ly_s), s_tag, fill=(140, 228, 255), font=f_small)
            asm_rad_m = float(getattr(cfg, "restricted_assembly_radius_m", 1.15))
            asm_rx = max(8, int(round(asm_rad_m * scale_x)))
            asm_ry = max(8, int(round(asm_rad_m * scale_y)))
            for team_a, a_lbl, tint_col in (
                ("blue", "蓝装配兑矿区(R57)", (110, 188, 255)),
                ("red", "红装配兑矿区(R57)", (255, 130, 118)),
            ):
                ax, ay = to_map_px(*_assembly_core_point(env.arena, team_a))
                bbox_a = [ax - asm_rx, ay - asm_ry, ax + asm_rx, ay + asm_ry]
                # Subtle dashed amber/team-tinted R57 restricted zone ring
                for deg in range(0, 360, 24):
                    mdraw.arc(bbox_a, deg, deg + 13, fill=(240, 178, 70), width=2)
                inner_bbox = [ax - asm_rx + 3, ay - asm_ry + 3, ax + asm_rx - 3, ay + asm_ry - 3]
                for deg in range(12, 372, 30):
                    mdraw.arc(inner_bbox, deg, deg + 12, fill=tint_col, width=1)
                tw_a = int(mdraw.textlength(a_lbl, font=f_small))
                mdraw.text((ax - tw_a // 2, ay + asm_ry + 3), a_lbl, fill=(235, 186, 92), font=f_small)
            # Mark Spring ore pickup stations (泉水取矿点) and Workbenches (装炮管工作台)
            for team_s, s_lbl, w_lbl, s_col, dx_s, dy_s, dx_w, dy_w in (
                ("blue", "蓝泉水(取矿)", "蓝工作台", (110, 208, 255), -92, -16, -72, 10),
                ("red", "红泉水(取矿)", "红工作台", (255, 146, 132), 12, 8, 12, -16),
            ):
                sx, sy = to_map_px(*_resource_station_point(env.arena, team_s))
                mdraw.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], outline=s_col, width=2)
                mdraw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(92, 232, 196))
                mdraw.text((sx + dx_s, sy + dy_s), s_lbl, fill=(142, 232, 212), font=f_small)
                wx, wy = to_map_px(*_semantic_anchor(env.arena, "workbench", team_s))
                mdraw.rectangle([wx - 6, wy - 6, wx + 6, wy + 6], outline=(255, 208, 92), width=2)
                mdraw.text((wx + dx_w, wy + dy_w), w_lbl, fill=(255, 214, 118), font=f_small)

        # Draw opening rune points
        for team_r, rpt, prog, act, col in (
            ("蓝符点", rune_pt_b, fr["b_rune_prog"], fr["b_rune_act"], (78, 168, 255)),
            ("红符点", rune_pt_r, fr["r_rune_prog"], fr["r_rune_act"], (255, 107, 107)),
        ):
            rx, ry = to_map_px(*rpt)
            r_px = 14
            mdraw.ellipse([rx - r_px, ry - r_px, rx + r_px, ry + r_px], outline=col, width=2)
            if act:
                mdraw.ellipse([rx - 7, ry - 7, rx + 7, ry + 7], fill=(255, 214, 102))
            elif prog > 0.0:
                pct = min(1.0, prog / 5.0)
                mdraw.arc([rx - 18, ry - 18, rx + 18, ry + 18], -90, -90 + int(360 * pct), fill=(255, 214, 102), width=3)
            mdraw.text((rx - 22, ry + 16), team_r + ("✓" if act else ""), fill=col, font=f_small)

        # Update trails
        bs = fr["robots"]["blue_sentry"]
        rs = fr["robots"]["red_sentry"]
        if bs["alive"]:
            blue_trail.append(to_map_px(bs["x"], bs["y"]))
        if rs["alive"]:
            red_trail.append(to_map_px(rs["x"], rs["y"]))
        if len(blue_trail) >= 2:
            mdraw.line(list(blue_trail), fill=(78, 168, 255), width=2)
        if len(red_trail) >= 2:
            mdraw.line(list(red_trail), fill=(255, 107, 107), width=2)

        # Blue sentry 6.5m range circle & model output waypoint goal_xy_m (clipped cleanly inside map)
        if bs["alive"]:
            bx, by = to_map_px(bs["x"], bs["y"])
            r65_x = int(6.5 * scale_x)
            r65_y = int(6.5 * scale_y)
            mdraw.ellipse([bx - r65_x, by - r65_y, bx + r65_x, by + r65_y], outline=(62, 118, 168), width=1)
            gx, gy = to_map_px(*fr["blue_goal"])
            steps_d = max(1, int(math.hypot(gx - bx, gy - by) / 14))
            for k in range(0, steps_d, 2):
                t0_d = k / steps_d
                t1_d = min(1.0, (k + 1) / steps_d)
                mdraw.line(
                    [bx + (gx - bx) * t0_d, by + (gy - by) * t0_d, bx + (gx - bx) * t1_d, by + (gy - by) * t1_d],
                    fill=(92, 225, 184),
                    width=3,
                )
            mdraw.ellipse([gx - 10, gy - 10, gx + 10, gy + 10], outline=(92, 225, 184), width=3)
            lbl_x = gx - 140 if gx > MAP_W - 170 else gx + 13
            mdraw.text((lbl_x, gy - 10), f"模型点位 ({fr['blue_goal'][0]:.1f},{fr['blue_goal'][1]:.1f})", fill=(92, 225, 184), font=f_small)

        # Draw official CAD outposts, bases & fortresses on map (color & label dynamically follow rebuilt owner!)
        for t_op, op_hp, op_owner in (
            ("blue", fr["b_outpost"], fr.get("b_outpost_owner", "blue")),
            ("red", fr["r_outpost"], fr.get("r_outpost_owner", "red")),
        ):
            ox, oy = to_map_px(*_objective_physical_center(env.arena, "outpost", t_op))
            pts = [(ox, oy - 12), (ox + 11, oy), (ox, oy + 12), (ox - 11, oy)]
            is_rebuilt_enemy = op_hp > 0 and op_owner != t_op
            eff_col = (78, 168, 255) if op_owner == "blue" else (255, 107, 107)
            if is_rebuilt_enemy:
                op_lbl = "红占前哨" if op_owner == "red" else "蓝占前哨"
            else:
                op_lbl = "蓝前哨" if t_op == "blue" else "红前哨"
            mdraw.polygon(pts, fill=eff_col if op_hp > 0 else (75, 85, 95), outline=(240, 248, 255))
            mdraw.text((ox - 24, oy + 14), f"{op_lbl} {op_hp:.0f}", fill=eff_col if op_hp > 0 else (120, 130, 140), font=f_small)
        if v8_physics:
            for t_b, b_lbl, b_hp, b_open, op_full, b_col in (
                ("blue", "蓝基地", fr["b_base"], fr["b_base_open"], fr["b_outpost_full"], (78, 168, 255)),
                ("red", "红基地", fr["r_base"], fr["r_base_open"], fr["r_outpost_full"], (255, 107, 107)),
            ):
                bx_m, by_m = to_map_px(*_objective_physical_center(env.arena, "base", t_b))
                sq = 13
                if b_open and b_hp > 0:
                    mdraw.rectangle(
                        [bx_m - sq - 4, by_m - sq - 4, bx_m + sq + 4, by_m + sq + 4],
                        outline=(255, 215, 75),
                        width=3,
                    )
                fill_c = ((36, 78, 128) if t_b == "blue" else (112, 38, 44)) if b_hp > 0 else (65, 72, 82)
                out_c = (255, 215, 75) if (b_open and b_hp > 0) else (b_col if b_hp > 0 else (115, 125, 135))
                mdraw.rectangle([bx_m - sq, by_m - sq, bx_m + sq, by_m + sq], fill=fill_c, outline=out_c, width=2)
                mdraw.rectangle([bx_m - 5, by_m - 5, bx_m + 5, by_m + 5], fill=b_col if b_hp > 0 else (90, 98, 108))
                if op_full and b_hp > 0:
                    sx_m, sy_m = bx_m + sq + 2, by_m - sq - 2
                    sh_pts = [
                        (sx_m, sy_m - 7),
                        (sx_m + 7, sy_m - 4),
                        (sx_m + 6, sy_m + 4),
                        (sx_m, sy_m + 8),
                        (sx_m - 6, sy_m + 4),
                        (sx_m - 7, sy_m - 4),
                    ]
                    mdraw.polygon(sh_pts, fill=(42, 198, 224), outline=(235, 250, 255))
                tag_b = "(盾)" if (op_full and b_hp > 0) else ("(开花)" if (b_open and b_hp > 0) else "")
                txt_b = f"{b_lbl} {b_hp:.0f}{tag_b}"
                tw_b = int(mdraw.textlength(txt_b, font=f_small))
                lbl_bx = max(6, min(MAP_W - tw_b - 6, bx_m - tw_b // 2))
                txt_col = (255, 215, 90) if (b_open and b_hp > 0) else (b_col if b_hp > 0 else (120, 130, 140))
                mdraw.text((lbl_bx, by_m + sq + 6), txt_b, fill=txt_col, font=f_small)
            for t_f, f_lbl, f_prog, b_open, f_col in (
                ("blue", "蓝堡垒", fr["b_fort_prog"], fr["b_base_open"], (78, 168, 255)),
                ("red", "红堡垒", fr["r_fort_prog"], fr["r_base_open"], (255, 107, 107)),
            ):
                fx, fy = to_map_px(*env.landmarks[t_f]["fortress"])
                hpts = [(fx + 13 * math.cos(math.radians(60 * k)), fy + 13 * math.sin(math.radians(60 * k))) for k in range(6)]
                mdraw.polygon(hpts, outline=f_col, fill=(40, 62, 88) if t_f == "blue" else (78, 36, 42))
                if f_prog > 0.0 and not b_open:
                    pct = min(1.0, f_prog / 10.0)
                    mdraw.arc([fx - 17, fy - 17, fx + 17, fy + 17], -90, -90 + int(360 * pct), fill=(255, 196, 64), width=3)
                lbl_s = f"{f_lbl}{'(开花!)' if b_open else ''}"
                mdraw.text((fx - 26, fy + 16), lbl_s, fill=(255, 215, 90) if b_open else f_col, font=f_small)

        # Hit rays (persist 5-8 frames for visibility; authoritative from env.last_substep_hit_events)
        for h in fr["hits"]:
            active_rays.append((8 if h["team"] == "dart" else (6 if h["team"] == "lob" else 5), h))
        next_rays = []
        for ttl, h in active_rays:
            p0 = to_map_px(*h["from"])
            p1 = to_map_px(*h["to"])
            if h["team"] == "dart":
                rcol = (225, 110, 255)
            elif h["team"] == "lob":
                rcol = (255, 155, 40)
            elif h["team"] == "outpost":
                rcol = (255, 200, 70)
            else:
                rcol = (120, 220, 255) if h["team"] == "blue" else (255, 145, 120)
            mdraw.line([p0, p1], fill=rcol, width=4 if h["team"] in ("lob", "dart") else 3)
            mx, my = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            if h["team"] == "dart":
                lbl_dmg = f"飞镖-{h['dmg']:.0f}"
            elif h["team"] == "lob":
                lbl_dmg = f"吊射-{h['dmg']:.0f}"
            else:
                lbl_dmg = f"-{h['dmg']:.0f}"
            mdraw.text((mx + 4, my - 12), lbl_dmg, fill=(245, 190, 255) if h["team"] == "dart" else (255, 230, 120), font=f_small)
            if ttl > 1:
                next_rays.append((ttl - 1, h))
        active_rays = next_rays

        # Robots
        for rid, r in fr["robots"].items():
            px, py = to_map_px(r["x"], r["y"])
            is_blue = rid.startswith("blue")
            is_sentry = rid.endswith("sentry")
            rad = 13 if is_sentry else (10 if "hero" in rid else 8)
            col = ((64, 165, 255) if is_blue else (255, 96, 96)) if r["alive"] else (85, 96, 110)
            outline = (240, 250, 255) if is_sentry and r["alive"] else (20, 28, 36)
            mdraw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col, outline=outline, width=2)
            if v9_realistic:
                if (not r["alive"]) and r.get("respawn_pct", 0.0) > 0.0:
                    rp = min(1.0, float(r["respawn_pct"]))
                    mdraw.ellipse([px - rad - 5, py - rad - 5, px + rad + 5, py + rad + 5], outline=(62, 78, 94), width=2)
                    mdraw.arc(
                        [px - rad - 5, py - rad - 5, px + rad + 5, py + rad + 5],
                        -90,
                        -90 + int(360 * rp),
                        fill=(92, 225, 184),
                        width=3,
                    )
                if r["alive"] and r.get("invuln", False):
                    mdraw.ellipse(
                        [px - rad - 3, py - rad - 3, px + rad + 3, py + rad + 3],
                        outline=(248, 252, 255),
                        width=2,
                    )
            if r["alive"] and (
                (is_blue and (fr["b_rune_rem"] > 0 or fr["b_lrune_rem"] > 0))
                or ((not is_blue) and (fr["r_rune_rem"] > 0 or fr["r_lrune_rem"] > 0))
            ):
                aura_col = (232, 121, 249) if ((is_blue and fr["b_lrune_rem"] > 0) or ((not is_blue) and fr["r_lrune_rem"] > 0)) else (255, 214, 102)
                mdraw.ellipse([px - rad - 4, py - rad - 4, px + rad + 4, py + rad + 4], outline=aura_col, width=2)
            bw = 38 if is_sentry else 28
            bx0, by0 = px - bw // 2, py - rad - 11
            mdraw.rectangle([bx0, by0, bx0 + bw, by0 + 5], fill=(30, 38, 48))
            frac_hp = max(0.0, min(1.0, r["hp"] / max(1.0, r["max_hp"])))
            if frac_hp > 0:
                mdraw.rectangle([bx0, by0, bx0 + int(bw * frac_hp), by0 + 5], fill=(92, 225, 184) if is_blue else (255, 118, 118))
            short = rid.replace("blue_", "蓝").replace("red_", "红").replace("sentry", "哨").replace("hero_engineer", "重").replace("standard_2", "步2").replace("standard", "步1")
            if v9_realistic and "standard" in rid:
                short = f"{short}L{r.get('level', 1)}"
            mdraw.text((px + rad + 4, py - 9), short, fill=(225, 236, 246) if r["alive"] else (120, 130, 142), font=f_small)
            if v9_realistic and r["alive"]:
                tags: List[Tuple[str, Tuple[int, int, int]]] = []
                if r.get("weakened", False):
                    tags.append(("[虚]", (165, 176, 190)))
                else:
                    if r.get("spin", False):
                        tags.append(("[陀]", (103, 232, 249)))
                    ld = float(r.get("leap_def", 0.0))
                    lc = float(r.get("leap_cool", 1.0))
                    if ld >= 0.49:
                        tags.append(("[50%防]", (255, 214, 92)))
                    elif ld > 0.0:
                        tags.append(("[25%防]", (112, 232, 200)))
                    elif lc > 1.0:
                        tags.append(("[1.5冷]", (125, 211, 252)))
                cur_x = px + rad + 6 + int(mdraw.textlength(short, font=f_small))
                for t_txt, t_col in tags:
                    mdraw.text((cur_x, py - 9), t_txt, fill=t_col, font=f_small)
                    cur_x += int(mdraw.textlength(t_txt, font=f_small)) + 2

        if v9_realistic and (fr["b_blind"] > 0.0 or fr["r_blind"] > 0.0):
            blind_pills: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = []
            if fr["b_blind"] > 0.0:
                blind_pills.append((f"⚡ 蓝方致盲 {fr['b_blind']:.1f}s", (24, 38, 60), (110, 195, 255)))
            if fr["r_blind"] > 0.0:
                blind_pills.append((f"⚡ 红方致盲 {fr['r_blind']:.1f}s", (58, 24, 28), (255, 128, 120)))
            pill_widths = [int(mdraw.textlength(t_p, font=f_body)) + 26 for t_p, _, _ in blind_pills]
            gap_p = 12
            total_pw = sum(pill_widths) + gap_p * (len(pill_widths) - 1)
            cur_px = (MAP_W - total_pw) // 2
            for (t_p, bg_p, bd_p), pw in zip(blind_pills, pill_widths):
                mdraw.rounded_rectangle([cur_px, 10, cur_px + pw, 38], radius=14, fill=bg_p, outline=bd_p, width=2)
                mdraw.text((cur_px + 13, 14), t_p, fill=(255, 224, 118), font=f_body)
                cur_px += pw + gap_p

        canvas.paste(map_layer, (MAP_X, MAP_Y))
        draw.rectangle([MAP_X, MAP_Y, MAP_X + MAP_W, MAP_Y + MAP_H], outline=(64, 86, 108), width=2)

        # Bottom strip under map: Model Decision Card + Live Event Log
        BY = MAP_Y + MAP_H + 16
        BH = H - BY - 20
        # Left card: Model output & V8 economy/fortress HUD
        draw.rounded_rectangle([MAP_X, BY, MAP_X + 620, BY + BH], radius=12, fill=(22, 31, 42), outline=(44, 60, 76), width=2)
        draw.text(
            (MAP_X + 16, BY + 10),
            "下层 RL 模型实时输出（192维态势 → 目标+姿态+偏移+预买血）" if v12_preheal else ("下层 RL 模型实时输出（188维态势合规 → 解耦目标+姿态+偏移）" if v11_tactical else ("下层 RL 模型实时输出（176维合规 → 解耦目标+姿态+偏移）" if v10_imca else "下层 RL 模型实时输出（131维输入 → 混合点位输出）")),
            fill=(92, 225, 184),
            font=f_h2,
        )
        act_cn = ACTION_ZH.get(fr["action_name"], fr["action_name"])
        dx_n, dy_n = fr["offset"]
        draw.text((MAP_X + 16, BY + 42), f"大方向动作：{act_cn} ({fr['action_name']})", fill=(235, 244, 252), font=f_body)
        draw.text((MAP_X + 16, BY + 68), f"连续点位偏移：(dx={dx_n:+.2f}, dy={dy_n:+.2f})  →  输出点位 ({fr['blue_goal'][0]:.2f}, {fr['blue_goal'][1]:.2f}) m", fill=(185, 210, 232), font=f_body)
        draw.text((MAP_X + 16, BY + 94), f"当前姿态：{bs['posture'].upper()}   |   锁定目标：{bs['locked'] or '无'}", fill=(185, 210, 232), font=f_body)
        badge_txt = "✓ 严格符合当前雷达语义任务" if fr["aligned"] else "• 结合局势自主避险/权衡"
        badge_col = (92, 225, 184) if fr["aligned"] else (255, 209, 102)
        draw.text((MAP_X + 16, BY + 124), badge_txt, fill=badge_col, font=f_h2)
        if fr["b_lrune_rem"] > 0:
            rune_txt = f"大符 {fr['b_lrune_rem']:.1f}s ({fr['b_lrune_atk']*100:.0f}%攻)"
        elif fr["b_rune_rem"] > 0:
            rune_txt = f"小符 {fr['b_rune_rem']:.1f}s (-25%伤)"
        elif fr["b_rune_prog"] > 0:
            rune_txt = f"小符读条 {fr['b_rune_prog']:.1f}/5.0s"
        else:
            rune_txt = "未激活"
        draw.text((MAP_X + 16, BY + 158), f"能量机关：{rune_txt}   |   基地护甲：蓝{'开花' if fr['b_base_open'] else '闭合'}/红{'开花' if fr['r_base_open'] else '闭合'}", fill=(255, 214, 102), font=f_body)
        if v8_physics:
            draw.text(
                (MAP_X + 16, BY + 186),
                f"控图 蓝{fr['b_ctrl']:.0f}/红{fr['r_ctrl']:.0f}  |  金币 蓝{fr['b_gold']:.0f}(+{fr['b_gold_rate']:.0f}/10s·L{fr['b_asm']}) / 红{fr['r_gold']:.0f}(+{fr['r_gold_rate']:.0f}/10s·L{fr['r_asm']})",
                fill=(185, 210, 232),
                font=f_small,
            )
            draw.text(
                (MAP_X + 16, BY + 209),
                f"已购弹药 17mm 蓝{fr['b_17mm']}/红{fr['r_17mm']} · 42mm 蓝{fr['b_42mm']}/红{fr['r_42mm']}",
                fill=(158, 206, 224),
                font=f_small,
            )
            b_def_s = _short_robot_zh(fr["b_fort_def"])
            r_def_s = _short_robot_zh(fr["r_fort_def"])
            draw.text(
                (MAP_X + 16, BY + 232),
                f"堡垒守军 蓝:{b_def_s}(备{fr['b_fort_ammo']}) / 红:{r_def_s}(备{fr['r_fort_ammo']})  |  通信:{'有雷达' if fr['b_comms'] else '断联'}",
                fill=(158, 206, 224),
                font=f_small,
            )
        else:
            draw.text((MAP_X + 16, BY + 194), f"控图：蓝{fr['b_ctrl']:.0f}/红{fr['r_ctrl']:.0f}  |  金币：蓝{fr['b_gold']:.0f}(L{fr['b_asm']})/红{fr['r_gold']:.0f}(L{fr['r_asm']})  |  通信:{'有' if fr['b_comms'] else '断联'}", fill=(185, 210, 232), font=f_body)

        # Right card under map: Event timeline
        EX = MAP_X + 638
        EW = MAP_W - 638
        draw.rounded_rectangle([EX, BY, EX + EW, BY + BH], radius=12, fill=(22, 31, 42), outline=(44, 60, 76), width=2)
        draw.text((EX + 16, BY + 12), "实时战局与队列事件记录", fill=(200, 220, 238), font=f_h2)
        for ei, (et, msg) in enumerate(fr["events"]):
            ey = BY + 50 + ei * 32
            draw.text((EX + 16, ey), f"[{et:5.1f}s]", fill=(92, 225, 184), font=f_body)
            draw.text((EX + 102, ey), msg, fill=(230, 238, 246), font=f_body)

        # Right sidebar (RX = 1326..1896): Semantic Queue + Unit HP Bars
        RX, RW = 1324, 572
        # Panel 1: Radar Semantic Task Queue
        QY, QH = 96, 520
        draw.rounded_rectangle([RX, QY, RX + RW, QY + QH], radius=12, fill=(22, 31, 42), outline=(44, 60, 76), width=2)
        snap = fr["snap"]
        draw.text((RX + 16, QY + 14), "上层雷达 · 语义任务队列（按顺序/事件插队）", fill=(92, 225, 184), font=f_h2)
        draw.text((RX + 16, QY + 44), f"队列代次 gen={snap.get('generation', 0)} · 状态={snap.get('status', '')} · 喂给模型: 当前+下一预告 (32维)", fill=(148, 174, 198), font=f_small)

        items = snap.get("items", [])
        # Show up to 6 items centered around active
        act_idx = snap.get("index", 0)
        start_i = max(0, act_idx - 1)
        shown = items[start_i : start_i + 6]
        for k, it in enumerate(shown):
            iy = QY + 76 + k * 70
            st = it["state"]
            is_next = (start_i + k) == (act_idx + 1)
            bg_c = (18, 56, 46) if st == "active" else ((34, 46, 62) if is_next else (16, 23, 32))
            bd_c = (92, 225, 184) if st == "active" else ((255, 209, 102) if is_next else (40, 52, 66))
            draw.rounded_rectangle([RX + 14, iy, RX + RW - 14, iy + 60], radius=9, fill=bg_c, outline=bd_c, width=2 if st == "active" else 1)
            tc = it["tactical_context"]
            sem_zh = f"{TACTIC_ZH.get(tc['tactic'], tc['tactic'])} · {PRIORITY_ZH.get(tc['priority'], tc['priority'])} · {AGGRESSION_ZH.get(tc['aggression'], tc['aggression'])}"
            st_lbl = "▶ 执行中" if st == "active" else ("→ 下一预告" if is_next else ("✓ 已完成" if st == "completed" else "待执行"))
            st_col = (92, 225, 184) if st == "active" else ((255, 209, 102) if is_next else (140, 160, 180))
            draw.text((RX + 24, iy + 8), f"{start_i + k + 1}. {it['item_id']}", fill=(235, 244, 252) if st != "completed" else (130, 146, 162), font=f_body)
            draw.text((RX + 24, iy + 34), sem_zh, fill=(175, 205, 225), font=f_small)
            draw.text((RX + RW - 110, iy + 18), st_lbl, fill=st_col, font=f_body)

        # Panel 2: Buildings & Robots HP
        HY = QY + QH + 16
        HH = H - HY - 20
        draw.rounded_rectangle([RX, HY, RX + RW, HY + HH], radius=12, fill=(22, 31, 42), outline=(44, 60, 76), width=2)
        draw.text((RX + 16, HY + 12), "双方核心单位与建筑血量", fill=(200, 220, 238), font=f_h2)

        b_s = fr["robots"]["blue_sentry"]
        r_s = fr["robots"]["red_sentry"]
        b_he = fr["robots"]["blue_hero_engineer"]
        r_he = fr["robots"]["red_hero_engineer"]
        b_st1 = fr["robots"]["blue_standard"]
        r_st1 = fr["robots"]["red_standard"]
        b_st2 = fr["robots"]["blue_standard_2"]
        r_st2 = fr["robots"]["red_standard_2"]

        def _heavy_tag(hr: Dict[str, Any], asm: int) -> str:
            if hr["phase"] == "mining":
                if hr.get("leg") == "pickup":
                    return f"L{asm}·泉水取矿"
                return f"L{asm}·中央兑矿"
            if hr["phase"] == "mounting_barrel":
                return f"L{asm}·装炮管"
            ph = PHASE_ZH.get(hr["phase"], hr["phase"])
            return f"L{asm}·{ph}·弹{hr['ammo']}"

        def _base_tag(hp: float, op_full: bool, b_open: bool) -> Tuple[str, Tuple[int, int, int]]:
            if hp <= 0:
                return "已毁", (140, 150, 162)
            if op_full:
                return "前哨护盾", (76, 215, 238)
            if b_open:
                return "护甲开花!", (255, 215, 75)
            return "护甲闭合", (148, 174, 198)

        b_base_tag, b_base_tcol = _base_tag(fr["b_base"], fr["b_outpost_full"], fr["b_base_open"])
        r_base_tag, r_base_tcol = _base_tag(fr["r_base"], fr["r_outpost_full"], fr["r_base_open"])
        ammo_col = (148, 218, 205)

        # Clean 2-column HP bar grid with compact V8/V9 ammo/phase/status tags
        bars_grid = [
            (("蓝哨兵(V13.1)" if v13_1_openings else ("蓝哨兵(V13)" if v13_aligned else ("蓝哨兵(V12)" if v12_preheal else ("蓝哨兵(V11)" if v11_tactical else ("蓝哨兵(V10)" if v10_imca else ("蓝哨兵(V9)" if v9_realistic else ("蓝哨兵(V8)" if v8_physics else "蓝哨兵(V6)"))))))), b_s["hp"], b_s["max_hp"], True, f"弹{b_s['ammo']}" if v8_physics else "", ammo_col),
            ("红哨兵", r_s["hp"], r_s["max_hp"], False, f"弹{r_s['ammo']}" if v8_physics else "", ammo_col),
            ("蓝重装", b_he["hp"], b_he["max_hp"], True, _heavy_tag(b_he, fr["b_asm"]) if v8_physics else f"L{fr['b_asm']}", (255, 214, 102)),
            ("红重装", r_he["hp"], r_he["max_hp"], False, _heavy_tag(r_he, fr["r_asm"]) if v8_physics else f"L{fr['r_asm']}", (255, 214, 102)),
            ("蓝1号步兵", b_st1["hp"], b_st1["max_hp"], True, f"弹{b_st1['ammo']}" if v8_physics else "", ammo_col),
            ("红1号步兵", r_st1["hp"], r_st1["max_hp"], False, f"弹{r_st1['ammo']}" if v8_physics else "", ammo_col),
            ("蓝2号步(符)", b_st2["hp"], b_st2["max_hp"], True, f"弹{b_st2['ammo']}" if v8_physics else "", ammo_col),
            ("红2号步(符)", r_st2["hp"], r_st2["max_hp"], False, f"弹{r_st2['ammo']}" if v8_physics else "", ammo_col),
            (
                "蓝前哨阵地",
                fr["b_outpost"],
                1000.0,
                fr.get("b_outpost_owner", "blue") == "blue",
                "已毁" if fr["b_outpost"] <= 0 else ("红方重建" if fr.get("b_outpost_owner", "blue") == "red" else ""),
                (255, 107, 107) if (fr["b_outpost"] > 0 and fr.get("b_outpost_owner", "blue") == "red") else (140, 150, 162),
            ),
            (
                "红前哨阵地",
                fr["r_outpost"],
                1000.0,
                fr.get("r_outpost_owner", "red") == "blue",
                "已毁" if fr["r_outpost"] <= 0 else ("蓝方重建" if fr.get("r_outpost_owner", "red") == "blue" else ""),
                (78, 168, 255) if (fr["r_outpost"] > 0 and fr.get("r_outpost_owner", "red") == "blue") else (140, 150, 162),
            ),
            ("蓝方基地", fr["b_base"], 10000.0, True, b_base_tag if v8_physics else "", b_base_tcol),
            ("红方基地", fr["r_base"], 10000.0, False, r_base_tag if v8_physics else "", r_base_tcol),
        ]
        for bi, (name, val, vmax, is_b, tag, tag_col) in enumerate(bars_grid):
            col_i = bi % 2
            row_i = bi // 2
            bx = RX + 16 + col_i * 276
            by = HY + 50 + row_i * 60
            draw.text((bx, by), f"{name} {val:.0f}/{vmax:.0f}", fill=(220, 232, 244), font=f_small)
            if tag:
                tw = int(draw.textlength(tag, font=f_small))
                draw.text((bx + 258 - tw, by), tag, fill=tag_col, font=f_small)
            draw.rounded_rectangle([bx, by + 22, bx + 258, by + 38], radius=4, fill=(32, 42, 54))
            frac = max(0.0, min(1.0, val / max(1.0, vmax)))
            if frac > 0:
                draw.rounded_rectangle([bx, by + 22, bx + int(258 * frac), by + 38], radius=4, fill=(78, 168, 255) if is_b else (255, 107, 107))

        if fi in preview_indices:
            canvas.save(preview_dir / preview_indices[fi])

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    # Verify full video decodability
    dec = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(out_mp4), "-f", "null", "-"], capture_output=True, text=True)
    if dec.returncode != 0:
        raise RuntimeError(f"Video decode verification failed: {dec.stderr}")

    return {
        "video": str(out_mp4),
        "frames": len(frames),
        "duration_s": round(len(frames) / fps, 2),
        "match_time_s": round(env.match_time_s, 2),
        "won_blue": bool(won_blue),
        "winner": winner,
        "preset": preset,
        "comms": comms,
        "opponent": opponent_spec,
        "cmd_acc": round(cur_decision["cmd_acc"], 3),
        "violations": int(env.restricted_zone_violations),
        "preview_frames": sorted(str(preview_dir / fn) for fn in preview_indices.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080p 25fps V6/V8/V9 Semantic-Queue Demo Video")
    parser.add_argument("--model", type=str, default=str(ROOT / "outputs/v6_semantic_main/sentry_policy_2027_v6_semantic.ts.pt"))
    parser.add_argument(
        "--opponent",
        type=str,
        default="v4_best",
        help="Opponent spec: scripted style, frozen champion (v2_seedA..v7_best), or arbitrary .pt/.ts.pt path",
    )
    parser.add_argument("--seed", type=int, default=720007)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/v6_semantic_main/replay/RMUC2027_V6_semantic_demo_seed720007.mp4"))
    parser.add_argument("--desktop-copy", type=str, default="", help="Optional path to copy rendered MP4 (empty = disabled)")
    parser.add_argument("--ffmpeg", type=str, default=None)
    parser.add_argument("--v8-physics", action="store_true", help="Enable full V8 realistic physics rules")
    parser.add_argument(
        "--v9-realistic",
        action="store_true",
        help="Enable full V9 realistic human-operator & complete rulebook simulation (implies --v8-physics)",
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
    parser.add_argument("--speed", type=int, default=1, help="Playback speed multiplier (1 or 2)")
    parser.add_argument(
        "--preset",
        type=str,
        default="central_control",
        choices=list(PRESET_TACTIC_NAMES),
        help="Pre-match semantic tactic preset queue",
    )
    parser.add_argument(
        "--comms",
        type=str,
        default="auto",
        choices=("auto", "on", "off"),
        help="Radar communications mode (auto|on|off)",
    )
    parser.add_argument("--title", type=str, default="", help="Optional header title override")
    parser.add_argument("--opp-label", type=str, default="", help="Optional opponent display label override")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg(args.ffmpeg)
    out_mp4 = Path(args.out)
    preview_dir = out_mp4.parent / "preview_frames"
    meta = render_demo(
        args.model,
        args.opponent,
        args.seed,
        out_mp4,
        preview_dir,
        ffmpeg,
        v8_physics=args.v8_physics or args.v9_realistic or args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1,
        v9_realistic=args.v9_realistic or args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1,
        v10_imca=args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1,
        v11_tactical=args.v11 or args.v12 or args.v13 or args.v13_1,
        v12_preheal=args.v12 or args.v13 or args.v13_1,
        v13_aligned=args.v13 or args.v13_1,
        v13_1_openings=args.v13_1,
        speed=args.speed,
        preset=args.preset,
        comms=args.comms,
        title=args.title or None,
        opp_label=args.opp_label or None,
    )
    if args.desktop_copy:
        dst = Path(args.desktop_copy)
        shutil.copy2(out_mp4, dst)
        meta["desktop_copy"] = str(dst)
    print(meta)


if __name__ == "__main__":
    main()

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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from rmuc2027_sim.deploy_adapter import SEMANTIC_POLICY_OBS_DIM, SentryPolicyAdapter
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    _heavy_lob_spots,
    _objective_physical_center,
    load_default_arena,
)
from rmuc2027_sim.map_25d import ArenaMap25D, HEAVY_STAIRS_BOUNDS, TUNNEL_BOUNDS
from rmuc2027_sim.opponents import make_opponent
from scripts.train_v6_semantic import (
    DEFAULT_V4_CKPT,
    DEFAULT_V5_CKPT,
    make_policy_opponent_99,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FFMPEG = (
    "/home/zwz666/Documents/Codex/2026-12-11/codex-threads-01a25a0a-f3f5-74c3-8040/"
    "work/replay_deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
)
DEFAULT_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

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
    """Render clean 2.5D CAD elevation & obstacle base image."""
    h_grid = arena.height_m  # (rows, cols), row 0 is y_min
    blocked = arena.nav_blocked
    rows, cols = h_grid.shape

    rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
    # Navigable terrain shaded by elevation (dark slate -> teal highland)
    elev_norm = np.clip(h_grid / 1.0, 0.0, 1.0)
    rgb[..., 0] = (24 + elev_norm * 36).astype(np.uint8)
    rgb[..., 1] = (34 + elev_norm * 68).astype(np.uint8)
    rgb[..., 2] = (46 + elev_norm * 78).astype(np.uint8)

    # Blocked cells (walls / pillars / high obstacles)
    obs_norm = np.clip((h_grid - 0.3) / 2.0, 0.0, 1.0)
    rgb[blocked, 0] = (54 + obs_norm[blocked] * 48).astype(np.uint8)
    rgb[blocked, 1] = (62 + obs_norm[blocked] * 44).astype(np.uint8)
    rgb[blocked, 2] = (74 + obs_norm[blocked] * 40).astype(np.uint8)

    # Flip vertically so y_max is at the top of the image
    img = Image.fromarray(np.flipud(rgb), mode="RGB").resize((map_w, map_h), Image.Resampling.BILINEAR)
    return img


def render_demo(
    model_path: str,
    opponent_spec: str,
    seed: int,
    out_mp4: Path,
    preview_dir: Path,
    ffmpeg: str,
    fps: int = 25,
    v8_physics: bool = False,
    speed: int = 1,
) -> Dict[str, Any]:
    arena = load_default_arena()
    assert isinstance(arena, ArenaMap25D)
    if v8_physics:
        cfg = MatchConfig.v8_realistic(domain_randomization=False)
    else:
        cfg = MatchConfig(
            domain_randomization=False,
            enable_second_infantry=True,
            opening_rune_probability=0.90,
            enable_semantic_queue=True,
        )
    if opponent_spec == "v4_best":
        ck = torch.load(DEFAULT_V4_CKPT, map_location="cpu", weights_only=True)
        opp_fn = make_policy_opponent_99(ck["model"] if "model" in ck else ck, deterministic=True)
        opp_label = "V4 冻结冠军"
    elif opponent_spec == "v5_best":
        ck = torch.load(DEFAULT_V5_CKPT, map_location="cpu", weights_only=True)
        opp_fn = make_policy_opponent_99(ck["model"] if "model" in ck else ck, deterministic=True)
        opp_label = "V5 冻结冠军"
    else:
        opp_fn = make_opponent(opponent_spec)
        opp_label = f"脚本 ({opponent_spec})"

    env = RMUC2027SentryEnv(arena=arena, config=cfg, opponent_policy=opp_fn, seed=seed)
    arena = env.arena  # Use env's arena (includes central obstacle LOS height fix when v8_physics=True)
    assert isinstance(arena, ArenaMap25D)
    adapter = SentryPolicyAdapter(model_path, team="blue", arena=arena, config=cfg, obs_dim=SEMANTIC_POLICY_OBS_DIM)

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
                        "alive": bool(r.alive),
                        "posture": r.posture.name.lower(),
                        "locked": r.locked_target_id,
                        "fire_block": r.fire_block_reason,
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
                "b_comms": bool(env.team_has_radar_comms["blue"]),
                "b_lob": bool(env.team_heavy_lob_enabled["blue"]),
                "r_lob": bool(env.team_heavy_lob_enabled["red"]),
                "b_lob_idx": int(env.team_heavy_lob_spot_idx["blue"]),
                "r_lob_idx": int(env.team_heavy_lob_spot_idx["red"]),
                "b_gold": float(env.team_gold["blue"]),
                "r_gold": float(env.team_gold["red"]),
                "b_asm": int(env.robots["blue_hero_engineer"].assembly_level),
                "r_asm": int(env.robots["red_hero_engineer"].assembly_level),
                "viol": int(env.restricted_zone_violations),
                "hits": hits,
                "events": list(event_log[-6:]),
            }
        )

    def wrapped_substep(dt: float) -> None:
        pre_hp = {rid: r.hp for rid, r in env.robots.items()}
        pre_outpost_b, pre_outpost_r = env.blue_outpost_hp, env.red_outpost_hp
        pre_base_b, pre_base_r = env.blue_base_hp, env.red_base_hp
        pre_rune_b = env.rune_activated["blue"]
        pre_rune_r = env.rune_activated["red"]
        pre_lrune_b = env.large_rune_buff_remaining_s["blue"] > 0.0
        pre_lrune_r = env.large_rune_buff_remaining_s["red"] > 0.0
        pre_open_b = env.base_armor_open["blue"]
        pre_open_r = env.base_armor_open["red"]
        orig_substep(dt)
        hits = []
        # Track outpost hits (all roles within [d_min, 5.5m])
        for target_team, pre_ohp, cur_ohp in (
            ("blue", pre_outpost_b, env.blue_outpost_hp),
            ("red", pre_outpost_r, env.red_outpost_hp),
        ):
            odmg = pre_ohp - cur_ohp
            if odmg > 0.5:
                ox, oy = _objective_physical_center(env.arena, "outpost", target_team)
                atk_team = "red" if target_team == "blue" else "blue"
                shooter = None
                best_d = 5.6
                for sid, sr in env.robots.items():
                    if sr.team == atk_team and sr.alive:
                        d = math.hypot(sr.x - ox, sr.y - oy)
                        if d <= best_d:
                            best_d = d
                            shooter = sr
                if shooter is not None:
                    hits.append({"from": (shooter.x, shooter.y), "to": (ox, oy), "team": "outpost", "dmg": round(odmg, 1)})
                if pre_ohp > 0.0 and cur_ohp <= 0.0:
                    event_log.append((env.match_time_s, f"击毁：{'蓝方' if target_team == 'blue' else '红方'}前哨站被摧毁！"))
        # Track base hits (42mm heavy lobbing or close-range attack)
        for target_team, pre_bhp, cur_bhp in (
            ("blue", pre_base_b, env.blue_base_hp),
            ("red", pre_base_r, env.red_base_hp),
        ):
            bdmg = pre_bhp - cur_bhp
            if bdmg > 0.5:
                bx_t, by_t = _objective_physical_center(env.arena, "base", target_team)
                atk_team = "red" if target_team == "blue" else "blue"
                atk_he = env.robots[f"{atk_team}_hero_engineer"]
                if atk_he.alive and bdmg >= 90.0:
                    hits.append({"from": (atk_he.x, atk_he.y), "to": (bx_t, by_t), "team": "lob", "dmg": round(bdmg, 1)})
                else:
                    shooter = min(
                        (sr for sr in env.robots.values() if sr.team == atk_team and sr.alive),
                        key=lambda sr: math.hypot(sr.x - bx_t, sr.y - by_t),
                        default=None,
                    )
                    if shooter is not None:
                        hits.append({"from": (shooter.x, shooter.y), "to": (bx_t, by_t), "team": "outpost", "dmg": round(bdmg, 1)})
        for rid, r in env.robots.items():
            dmg = pre_hp[rid] - r.hp
            if dmg > 0.5:
                # Attribute hit line from nearest alive opposing shooter with LOS & <=6.5m
                shooter_id = None
                best_d = 6.6
                for sid, sr in env.robots.items():
                    if sr.team != r.team and sr.alive:
                        d = math.hypot(sr.x - r.x, sr.y - r.y)
                        if d <= best_d and env._has_robot_los(sr, r):
                            best_d = d
                            shooter_id = sid
                if shooter_id is not None:
                    sr = env.robots[shooter_id]
                    hits.append(
                        {
                            "from": (sr.x, sr.y),
                            "to": (r.x, r.y),
                            "team": sr.team,
                            "dmg": round(dmg, 1),
                        }
                    )
            if pre_hp[rid] > 0.0 and not r.alive:
                label = rid.replace("blue_", "蓝").replace("red_", "红").replace("sentry", "哨兵").replace("hero_engineer", "重装").replace("standard_2", "2号步兵").replace("standard", "1号步兵")
                event_log.append((env.match_time_s, f"击毁：{label} 阵亡"))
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

    obs, info = env.reset(seed=seed)
    last_item = info.get("semantic_item_id")
    event_log.append((0.0, f"开局任务：{last_item}"))
    snapshot_frame([])

    aligned_cnt = 0
    total_cnt = 0
    while True:
        act_id, (dx_n, dy_n) = adapter.predict_action_and_offset(obs)
        cur_decision["action_name"] = TacticalAction(act_id).name
        cur_decision["offset"] = (dx_n, dy_n)
        pre_ctx = env.current_semantic_context.get("blue")
        cur_decision["aligned"] = bool(env._semantic_alignment_reward(act_id, pre_ctx) > 0.0)
        obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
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
            b_alive = env.robots["blue_sentry"].alive
            r_alive = env.robots["red_sentry"].alive
            winner = "蓝方 V6 获胜" if (b_alive and not r_alive) or (b_alive == r_alive and env.blue_control_score >= env.red_control_score) else "红方获胜"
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
        title_str = (
            "RMUC 2027 V8 真实物理校验演示 · 官方前哨/堡垒开花/大符/重装吊射+三级台阶/非对称3D视线"
            if v8_physics
            else "RMUC 2027 哨兵 V6 分层决策演示 · 雷达语义队列 → RL 模型 → 点位控制"
        )
        draw.text((24, 16), title_str, fill=(235, 244, 252), font=f_title)
        sub_str = (
            f"蓝方: {Path(model_path).stem}  vs  红方: {opp_label}  |  通信:{'有雷达' if fr['b_comms'] else '无通信(6.5m本地)'} · 吊射:{'B'+str(fr['b_lob_idx']+1) if fr['b_lob'] else '前线'}/{'R'+str(fr['r_lob_idx']+1) if fr['r_lob'] else '前线'} · 种子 {seed}"
            if v8_physics
            else f"蓝方: V6 语义分层模型 (131维+点位偏移)   vs   红方: {opp_label}   |   规则: 双步兵 · 开局打符 · 6.5m统一射程 · 90%锁定 · 种子 {seed}"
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

        # Draw official CAD outposts, bases & fortresses on map
        for t_op, op_lbl, op_hp, op_col in (
            ("blue", "蓝前哨", fr["b_outpost"], (78, 168, 255)),
            ("red", "红前哨", fr["r_outpost"], (255, 107, 107)),
        ):
            ox, oy = to_map_px(*_objective_physical_center(env.arena, "outpost", t_op))
            pts = [(ox, oy - 12), (ox + 11, oy), (ox, oy + 12), (ox - 11, oy)]
            mdraw.polygon(pts, fill=op_col if op_hp > 0 else (75, 85, 95), outline=(240, 248, 255))
            mdraw.text((ox - 20, oy + 14), f"{op_lbl} {op_hp:.0f}", fill=op_col if op_hp > 0 else (120, 130, 140), font=f_small)
        if v8_physics:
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

        # Hit rays (persist 5 frames for visibility)
        for h in fr["hits"]:
            active_rays.append((6 if h["team"] == "lob" else 5, h))
        next_rays = []
        for ttl, h in active_rays:
            p0 = to_map_px(*h["from"])
            p1 = to_map_px(*h["to"])
            if h["team"] == "lob":
                rcol = (255, 155, 40)
            elif h["team"] == "outpost":
                rcol = (255, 200, 70)
            else:
                rcol = (120, 220, 255) if h["team"] == "blue" else (255, 145, 120)
            mdraw.line([p0, p1], fill=rcol, width=4 if h["team"] == "lob" else 3)
            mx, my = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            lbl_dmg = f"吊射-{h['dmg']:.0f}" if h["team"] == "lob" else f"-{h['dmg']:.0f}"
            mdraw.text((mx + 4, my - 12), lbl_dmg, fill=(255, 230, 120), font=f_small)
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
            if r["alive"] and ((is_blue and fr["b_rune_rem"] > 0) or ((not is_blue) and fr["r_rune_rem"] > 0)):
                mdraw.ellipse([px - rad - 4, py - rad - 4, px + rad + 4, py + rad + 4], outline=(255, 214, 102), width=2)
            bw = 38 if is_sentry else 28
            bx0, by0 = px - bw // 2, py - rad - 11
            mdraw.rectangle([bx0, by0, bx0 + bw, by0 + 5], fill=(30, 38, 48))
            frac_hp = max(0.0, min(1.0, r["hp"] / max(1.0, r["max_hp"])))
            if frac_hp > 0:
                mdraw.rectangle([bx0, by0, bx0 + int(bw * frac_hp), by0 + 5], fill=(92, 225, 184) if is_blue else (255, 118, 118))
            short = rid.replace("blue_", "蓝").replace("red_", "红").replace("sentry", "哨").replace("hero_engineer", "重").replace("standard_2", "步2").replace("standard", "步1")
            mdraw.text((px + rad + 4, py - 9), short, fill=(225, 236, 246) if r["alive"] else (120, 130, 142), font=f_small)

        canvas.paste(map_layer, (MAP_X, MAP_Y))
        draw.rectangle([MAP_X, MAP_Y, MAP_X + MAP_W, MAP_Y + MAP_H], outline=(64, 86, 108), width=2)

        # Bottom strip under map: Model Decision Card + Live Event Log
        BY = MAP_Y + MAP_H + 16
        BH = H - BY - 20
        # Left card: Model output
        draw.rounded_rectangle([MAP_X, BY, MAP_X + 620, BY + BH], radius=12, fill=(22, 31, 42), outline=(44, 60, 76), width=2)
        draw.text((MAP_X + 16, BY + 12), "下层 RL 模型实时输出（131维输入 → 混合点位输出）", fill=(92, 225, 184), font=f_h2)
        act_cn = ACTION_ZH.get(fr["action_name"], fr["action_name"])
        dx_n, dy_n = fr["offset"]
        draw.text((MAP_X + 16, BY + 48), f"大方向动作：{act_cn} ({fr['action_name']})", fill=(235, 244, 252), font=f_body)
        draw.text((MAP_X + 16, BY + 78), f"连续点位偏移：(dx={dx_n:+.2f}, dy={dy_n:+.2f})  →  输出点位 ({fr['blue_goal'][0]:.2f}, {fr['blue_goal'][1]:.2f}) m", fill=(185, 210, 232), font=f_body)
        draw.text((MAP_X + 16, BY + 108), f"当前姿态：{bs['posture'].upper()}   |   锁定目标：{bs['locked'] or '无'}", fill=(185, 210, 232), font=f_body)
        badge_txt = "✓ 严格符合当前雷达语义任务" if fr["aligned"] else "• 结合局势自主避险/权衡"
        badge_col = (92, 225, 184) if fr["aligned"] else (255, 209, 102)
        draw.text((MAP_X + 16, BY + 144), badge_txt, fill=badge_col, font=f_h2)
        if fr["b_lrune_rem"] > 0:
            rune_txt = f"大符 {fr['b_lrune_rem']:.1f}s ({fr['b_lrune_atk']*100:.0f}%攻)"
        elif fr["b_rune_rem"] > 0:
            rune_txt = f"小符 {fr['b_rune_rem']:.1f}s (-25%伤)"
        elif fr["b_rune_prog"] > 0:
            rune_txt = f"小符读条 {fr['b_rune_prog']:.1f}/5.0s"
        else:
            rune_txt = "未激活"
        draw.text((MAP_X + 16, BY + 184), f"能量机关：{rune_txt}   |   基地护甲：蓝{'开花' if fr['b_base_open'] else '闭合'}/红{'开花' if fr['r_base_open'] else '闭合'}", fill=(255, 214, 102), font=f_body)
        draw.text((MAP_X + 16, BY + 214), f"控图：蓝{fr['b_ctrl']:.0f}/红{fr['r_ctrl']:.0f}  |  金币：蓝{fr['b_gold']:.0f}(L{fr['b_asm']})/红{fr['r_gold']:.0f}(L{fr['r_asm']})  |  通信:{'有' if fr['b_comms'] else '断联'}", fill=(185, 210, 232), font=f_body)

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
        bars = [
            ("蓝方哨兵 (V6)", fr["robots"]["blue_sentry"]["hp"], 400.0, True),
            ("红方哨兵", fr["robots"]["red_sentry"]["hp"], 400.0, False),
            ("蓝方重装", fr["robots"]["blue_hero_engineer"]["hp"], 400.0, True),
            ("红方重装", fr["robots"]["red_hero_engineer"]["hp"], 400.0, False),
            ("蓝步1 / 蓝步2", fr["robots"]["blue_standard"]["hp"] + fr["robots"]["blue_standard_2"]["hp"], 500.0, True),
            ("红步1 / 红步2", fr["robots"]["red_standard"]["hp"] + fr["robots"]["red_standard_2"]["hp"], 500.0, False),
            ("蓝前哨 / 红前哨", fr["b_outpost"], 1000.0, True),
            ("红前哨站", fr["r_outpost"], 1000.0, False),
            ("蓝方基地", fr["b_base"], 10000.0, True),
            ("红方基地", fr["r_base"], 10000.0, False),
        ]
        # Clean 2-column HP bar grid
        bars_grid = [
            ("蓝哨兵 (V8)" if v8_physics else "蓝哨兵 (V6)", fr["robots"]["blue_sentry"]["hp"], fr["robots"]["blue_sentry"]["max_hp"], True),
            ("红哨兵", fr["robots"]["red_sentry"]["hp"], fr["robots"]["red_sentry"]["max_hp"], False),
            ("蓝重装", fr["robots"]["blue_hero_engineer"]["hp"], fr["robots"]["blue_hero_engineer"]["max_hp"], True),
            ("红重装", fr["robots"]["red_hero_engineer"]["hp"], fr["robots"]["red_hero_engineer"]["max_hp"], False),
            ("蓝1号步兵", fr["robots"]["blue_standard"]["hp"], fr["robots"]["blue_standard"]["max_hp"], True),
            ("红1号步兵", fr["robots"]["red_standard"]["hp"], fr["robots"]["red_standard"]["max_hp"], False),
            ("蓝2号步兵(打符)", fr["robots"]["blue_standard_2"]["hp"], fr["robots"]["blue_standard_2"]["max_hp"], True),
            ("红2号步兵(打符)", fr["robots"]["red_standard_2"]["hp"], fr["robots"]["red_standard_2"]["max_hp"], False),
            ("蓝前哨站", fr["b_outpost"], 1000.0, True),
            ("红前哨站", fr["r_outpost"], 1000.0, False),
            ("蓝方基地", fr["b_base"], 10000.0, True),
            ("红方基地", fr["r_base"], 10000.0, False),
        ]
        for bi, (name, val, vmax, is_b) in enumerate(bars_grid):
            col_i = bi % 2
            row_i = bi // 2
            bx = RX + 16 + col_i * 276
            by = HY + 50 + row_i * 60
            draw.text((bx, by), f"{name}: {val:.0f}/{vmax:.0f}", fill=(220, 232, 244), font=f_small)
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
        "cmd_acc": round(cur_decision["cmd_acc"], 3),
        "violations": int(env.restricted_zone_violations),
        "preview_frames": sorted(str(preview_dir / fn) for fn in preview_indices.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080p 25fps V6 Semantic-Queue Demo Video")
    parser.add_argument("--model", type=str, default=str(ROOT / "outputs/v6_semantic_main/sentry_policy_2027_v6_semantic.ts.pt"))
    parser.add_argument("--opponent", type=str, default="v4_best")
    parser.add_argument("--seed", type=int, default=720007)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/v6_semantic_main/replay/RMUC2027_V6_semantic_demo_seed720007.mp4"))
    parser.add_argument("--desktop-copy", type=str, default="/home/zwz666/桌面/RMUC2027_V6_语义队列演示视频.mp4")
    parser.add_argument("--ffmpeg", type=str, default=None)
    parser.add_argument("--v8-physics", action="store_true", help="Enable full V8 realistic physics rules")
    parser.add_argument("--speed", type=int, default=1, help="Playback speed multiplier (1 or 2)")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg(args.ffmpeg)
    out_mp4 = Path(args.out)
    preview_dir = out_mp4.parent / "preview_frames"
    meta = render_demo(args.model, args.opponent, args.seed, out_mp4, preview_dir, ffmpeg, v8_physics=args.v8_physics, speed=args.speed)
    if args.desktop_copy:
        dst = Path(args.desktop_copy)
        shutil.copy2(out_mp4, dst)
        meta["desktop_copy"] = str(dst)
    print(meta)


if __name__ == "__main__":
    main()

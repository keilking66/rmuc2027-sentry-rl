"""RMUC 2027 Robot & Team Capability Profile System (Seed-Deterministic Randomization).

Centralizes:
  1. Official RMUC 2027 §5.5.1 & §5.5.2 attribute tables (Tables 5-15, 5-16, 5-17, 5-18)
     for Infantry pre-match Chassis (功率优先 / 血量优先) & Launcher (爆发优先 / 冷却优先),
     Heavy Robot assembly stages, and Autonomous Sentry specs.
  2. Power-limit-based movement speed estimation (`estimate_speed_from_power_w`) derived
     from official chassis power limits (45W..100W) and role chassis mass.
  3. Per-robot terrain traversal capabilities (sampled independently per robot from
     configured competition prior probabilities, allowing Infantry 1 & 2 to differ):
       - Our Sentry (`blue_sentry`): fixed `tunnel_only` (no stairs, no bumpy road ever)
       - Enemy Sentry (`red_sentry`): 10% `stairs_only` (no tunnels, no bumpy road) /
         10% `bumpy_only` (bumpy road + ramps only; no tunnels, no stairs) /
         80% `tunnel_only` (no stairs, no bumpy road)
       - Infantry (`standard`, `standard_2`): 5% `all_terrain` / 70% `tunnel_only` / 25% `stairs_only`
       - Heavy (`hero_engineer`, two mutually exclusive builds):
           * 35%: pre-barrel `tunnel_only` -> post-barrel `flat_only` (neither tunnels nor stairs)
           * 65%: pre-barrel `stairs_only` -> post-barrel `stairs_only` (1/2/3-step stairs, no tunnels)
  4. Combat doctrine & spinning/anti-spin vision profile:
       - Heavy doctrine: 70% `lob` (base lobbing) / 30% `frontline` (direct combat)
       - Vision tiers (`weak` / `mid` / `strong`): anti-spin hit mult centered on baseline
         1.0x (preserving existing anti-spin accuracy), while non-spinning targets take
         higher accuracy.
       - Spin tendency & team NPC archetype sampled deterministically per episode seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Tuple

import numpy as np

from .rmuc2026_empirical_data import (
    IMCA_OFFICIAL_RECORDS,
    NON_IMCA_OFFICIAL_RECORDS,
    RMUC2026_DART_RDMOVE_HIT_RATE_RANGE,
    RMUC2026_DART_STATIONARY_HIT_RATE_RANGE,
)

TerrainMode = Literal["tunnel_only", "stairs_only", "bumpy_only", "all_terrain", "flat_only"]
InfantryChassisType = Literal["power", "hp"]
InfantryLauncherType = Literal["burst", "cooling"]
HeavyDoctrine = Literal["lob", "frontline"]
VisionTier = Literal["weak", "mid", "strong"]
RadarTier = Literal["offline", "weak", "mid", "strong"]

# Official RMUC 2026 148-team `robot_data.json` radar calibration:
# - eaRadarMarkerTime: 11.5% zero, p25=125.5s, p50=436.5s, p75=846.1s, p90=1402.1s, max=1967.0s
# - eaRadarParseSuccCnt (double-vuln): 49.3% zero, p50=0.30, p75=1.40, p90=2.00
# Maps tier -> (acc_prob, semi_prob, double_vuln_trigger_prob, trigger_delay_s)
RADAR_TIER_SPECS: Dict[RadarTier, Tuple[float, float, float, float]] = {
    "offline": (0.00, 0.00, 0.00, 999.0),
    "weak": (0.52, 0.18, 0.25, 18.0),
    "mid": (0.68, 0.18, 0.75, 8.0),
    "strong": (0.82, 0.13, 1.00, 0.0),
}

# Official RMUC 2027 Table 5-15: Infantry cumulative XP thresholds for Levels 1..10 (p. 90)
INFANTRY_XP_THRESHOLDS: Tuple[int, ...] = (
    0,     # Lv 1
    550,   # Lv 2
    1100,  # Lv 3
    1650,  # Lv 4
    2200,  # Lv 5
    2750,  # Lv 6
    3300,  # Lv 7
    3850,  # Lv 8
    4400,  # Lv 9
    5000,  # Lv 10
)

# Official RMUC 2027 Table 5-17: Infantry Chassis Specs by (type, level 1..10) -> (max_hp, power_w) (pp. 92-93)
INFANTRY_CHASSIS_TABLE: Dict[InfantryChassisType, Tuple[Tuple[float, float], ...]] = {
    "power": (
        (150.0, 60.0),   # Lv 1
        (175.0, 65.0),   # Lv 2
        (200.0, 70.0),   # Lv 3
        (225.0, 75.0),   # Lv 4
        (250.0, 80.0),   # Lv 5
        (275.0, 85.0),   # Lv 6
        (300.0, 90.0),   # Lv 7
        (325.0, 95.0),   # Lv 8
        (350.0, 100.0),  # Lv 9
        (400.0, 100.0),  # Lv 10
    ),
    "hp": (
        (200.0, 45.0),   # Lv 1
        (225.0, 50.0),   # Lv 2
        (250.0, 55.0),   # Lv 3
        (275.0, 60.0),   # Lv 4
        (300.0, 65.0),   # Lv 5
        (325.0, 70.0),   # Lv 6
        (350.0, 75.0),   # Lv 7
        (375.0, 80.0),   # Lv 8
        (400.0, 90.0),   # Lv 9
        (400.0, 100.0),  # Lv 10
    ),
}

# Official RMUC 2027 Table 5-18: Infantry 17mm Launcher Specs by (type, level 1..10) -> (max_heat, cooling_per_s) (pp. 93-94)
INFANTRY_LAUNCHER_TABLE: Dict[InfantryLauncherType, Tuple[Tuple[float, float], ...]] = {
    "burst": (
        (170.0, 5.0),   # Lv 1
        (180.0, 7.0),   # Lv 2
        (190.0, 9.0),   # Lv 3
        (200.0, 11.0),  # Lv 4
        (210.0, 12.0),  # Lv 5
        (220.0, 13.0),  # Lv 6
        (230.0, 14.0),  # Lv 7
        (240.0, 16.0),  # Lv 8
        (250.0, 18.0),  # Lv 9
        (260.0, 20.0),  # Lv 10
    ),
    "cooling": (
        (40.0, 12.0),   # Lv 1
        (48.0, 14.0),   # Lv 2
        (56.0, 16.0),   # Lv 3
        (64.0, 18.0),   # Lv 4
        (72.0, 20.0),   # Lv 5
        (80.0, 22.0),   # Lv 6
        (88.0, 24.0),   # Lv 7
        (96.0, 26.0),   # Lv 8
        (104.0, 28.0),  # Lv 9
        (120.0, 30.0),  # Lv 10
    ),
}

# Official RMUC 2027 Table 5-16: Heavy Robot Assembly Stages -> (max_hp, power_w) (pp. 91-92)
HEAVY_STAGE_TABLE: Dict[int, Tuple[float, float]] = {
    0: (400.0, 50.0),
    1: (450.0, 50.0),
    2: (500.0, 50.0),
    3: (600.0, 50.0),
    4: (600.0, 50.0),
}

# Official RMUC 2027 Autonomous Sentry fixed spec (p. 28): (max_hp, power_w, max_heat, cooling_per_s)
SENTRY_AUTO_SPEC: Tuple[float, float, float, float] = (400.0, 100.0, 260.0, 30.0)

# Vision tier presets: (anti_spin_hit_mult, non_spin_hit_mult)
# Expected enemy anti_spin_hit_mult = 0.25*0.75 + 0.50*1.00 + 0.25*1.20 = 0.9875 (~1.00 baseline)
VISION_TIER_MULTIPLIERS: Dict[VisionTier, Tuple[float, float]] = {
    "weak": (0.75, 0.92),
    "mid": (1.00, 1.00),
    "strong": (1.20, 1.12),
}

TEAM_ARCHETYPES_POOL: Tuple[str, ...] = (
    "balanced_pro",
    "aggressive_push",
    "miner_escort",
    "rune_fortress_macro",
    "opportunist_counter",
)


def level_from_xp(xp: float) -> int:
    """Return official RMUC 2027 infantry level (1..10) from cumulative XP (Table 5-15)."""
    lvl = 1
    for idx, thresh in enumerate(INFANTRY_XP_THRESHOLDS, start=1):
        if xp >= thresh:
            lvl = idx
        else:
            break
    return lvl


def infantry_stats_for_level(
    chassis_type: InfantryChassisType,
    launcher_type: InfantryLauncherType,
    level: int,
) -> Dict[str, float]:
    """Return official RMUC 2027 Table 5-17/5-18 stats + estimated speed for an infantry robot."""
    lv_idx = max(0, min(9, int(level) - 1))
    max_hp, power_w = INFANTRY_CHASSIS_TABLE[chassis_type][lv_idx]
    max_heat, cooling_per_s = INFANTRY_LAUNCHER_TABLE[launcher_type][lv_idx]
    return {
        "level": float(lv_idx + 1),
        "max_hp": float(max_hp),
        "chassis_power_w": float(power_w),
        "max_heat": float(max_heat),
        "cooling_per_s": float(cooling_per_s),
        "speed_mps": estimate_speed_from_power_w("standard", power_w),
    }


@dataclass(frozen=True)
class AlignedPhysicsSpec:
    """RMUL/RMUC 2027 aligned per-role physical specification (separate mass_kg vs collision_mass_weight)."""

    collision_radius_m: float
    mass_kg: float
    collision_mass_weight: float
    nominal_speed_mps: float
    max_accel_mps2: float
    braking_accel_mps2: float
    max_spin_rad_s: float
    target_hit_bonus: float = 1.0


def aligned_robot_physics_spec(
    role: str,
    power_w: float,
    *,
    barrel_installed: bool = True,
) -> AlignedPhysicsSpec:
    """Return RMUL/RMUC 2027 aligned physical properties (pending real-vehicle calibration for non-sentry)."""
    if role == "hero_engineer":
        if barrel_installed:
            return AlignedPhysicsSpec(
                collision_radius_m=0.36,
                mass_kg=30.0,
                collision_mass_weight=2.5,
                nominal_speed_mps=1.15,
                max_accel_mps2=1.00,
                braking_accel_mps2=1.05,
                max_spin_rad_s=0.8,
                target_hit_bonus=1.28,
            )
        return AlignedPhysicsSpec(
            collision_radius_m=0.32,
            mass_kg=24.0,
            collision_mass_weight=2.0,
            nominal_speed_mps=1.32,
            max_accel_mps2=1.25,
            braking_accel_mps2=1.20,
            max_spin_rad_s=0.0,
            target_hit_bonus=1.15,
        )
    if role == "sentry":
        return AlignedPhysicsSpec(
            collision_radius_m=0.28,
            mass_kg=22.0,
            collision_mass_weight=1.2,
            nominal_speed_mps=2.20,
            max_accel_mps2=2.00,
            braking_accel_mps2=1.50,
            max_spin_rad_s=6.0,
            target_hit_bonus=1.0,
        )
    # Infantry (standard): 75W HP-priority aligns to 1.93 m/s (scaled by (P/75)^0.45 across Lv1..10)
    p = max(25.0, min(200.0, float(power_w)))
    inf_spd = round(float(1.93 * ((p / 75.0) ** 0.45)), 3)
    return AlignedPhysicsSpec(
        collision_radius_m=0.28,
        mass_kg=18.0,
        collision_mass_weight=1.0,
        nominal_speed_mps=inf_spd,
        max_accel_mps2=1.85,
        braking_accel_mps2=1.50,
        max_spin_rad_s=4.0,
        target_hit_bonus=1.0,
    )


def estimate_speed_from_power_w(role: str, power_w: float) -> float:
    """Realistic battlefield cruise-speed estimate (m/s) from official RMUC 2027 chassis power limit (W).

    Uses sublinear drivetrain scaling `v = v_base * (P / P_ref)^0.45` accounting for chassis mass,
    turning/aiming/obstacle-avoidance effective arena speed:
      - Infantry (`standard`, ~12-15 kg): P_ref=60W -> 1.75 m/s (45W->1.54, 60W->1.75, 80W->1.99, 100W->2.20)
      - Sentry   (`sentry`,   ~18-22 kg): P_ref=100W -> 3.00 m/s (V12.5+ overrides to real field-tested 1.25 m/s)
      - Heavy    (`hero_engineer`, ~28-35 kg dual-arm + 42mm): P_ref=50W -> 1.15 m/s
    """
    p = max(25.0, min(200.0, float(power_w)))
    if role == "hero_engineer":
        v_base, p_ref = 1.15, 50.0
    elif role == "sentry":
        v_base, p_ref = 3.00, 100.0
    else:
        v_base, p_ref = 1.75, 60.0
    return round(float(v_base * ((p / p_ref) ** 0.45)), 3)


@dataclass(frozen=True)
class CapabilityPriorConfig:
    """Prior probability table used to generate seed-deterministic robot & team capability profiles."""

    # Sentry terrain traversal:
    # - Our sentry (blue): fixed tunnel_only (cannot climb any stairs, forbidden on bumpy road)
    # - Enemy sentry (red): 10% stairs_only (no tunnels/bumpy), 10% bumpy_only (no tunnels/stairs),
    #   80% tunnel_only (no stairs/bumpy)
    enemy_sentry_stairs_prob: float = 0.10
    enemy_sentry_bumpy_prob: float = 0.10

    # Infantry terrain traversal:
    # - Our infantry (blue): 10% both `tunnel_only`, 90% one `tunnel_only` + one `stairs_only`
    # - Enemy infantry (red, sampled independently): 5% `all_terrain`, 70% `tunnel_only`, 25% `stairs_only`
    blue_infantry_both_tunnel_prob: float = 0.10
    infantry_all_terrain_prob: float = 0.05
    infantry_tunnel_only_prob: float = 0.70
    infantry_stairs_only_prob: float = 0.25

    # Radar tier priors calibrated from RMUC 2026 official 148-team robot_data.json
    radar_offline_prob: float = 0.12
    radar_weak_prob: float = 0.38
    radar_mid_prob: float = 0.30
    radar_strong_prob: float = 0.20

    # Infantry pre-match Referee System performance selections (Tables 5-17 & 5-18):
    # Empirical RMUC 2026 official broadcast video audit (12 Finals + Regional matches, 43 Lv1 infantry):
    # 13/43 (30.2%) power-priority (150 HP) vs 30/43 (69.8%) hp-priority (200 HP).
    infantry_chassis_power_prob: float = 0.30   # vs 0.70 hp (血量优先)
    infantry_launcher_burst_prob: float = 0.50  # vs 0.50 cooling (冷却优先; not shown on broadcast HUD)

    # Heavy Robot terrain & combat doctrine (two mutually exclusive hardware builds):
    # - 35% low-chassis build: pre-barrel `tunnel_only` -> post-barrel `flat_only` (neither tunnels nor stairs)
    # - 65% stair-climbing build: pre-barrel `stairs_only` -> post-barrel `stairs_only` (incl. 3-step stairs)
    heavy_pre_barrel_tunnel_prob: float = 0.35
    heavy_lob_doctrine_prob: float = 0.70  # 70% base lobbing vs 30% direct frontline combat

    # Anti-spin / non-spin vision tier priors (weak / mid / strong)
    vision_weak_prob: float = 0.25
    vision_mid_prob: float = 0.50
    vision_strong_prob: float = 0.25

    # Our team anchoring: keep our sentry's real-world hardware fixed (tunnel_only, baseline vision)
    anchor_blue_sentry_vision: bool = True
    blue_sentry_anti_spin_mult: float = 1.00
    blue_sentry_non_spin_mult: float = 1.00
    blue_sentry_vision_dr_jitter: float = 0.08  # +/-8% only when domain_randomization=True

    # Spinning physics & accuracy tuning:
    # - Against spinning targets: preserves existing V8/V9 baseline curve (* anti_spin_hit_mult)
    # - Against non-spinning targets: boosts accuracy (* non_spin_close_boost / non_spin_far_boost)
    spin_speed_mult: float = 0.55
    non_spin_close_hit_boost: float = 1.22  # <= 3.0m: 0.75 -> 0.915
    non_spin_far_hit_boost: float = 1.75    # 3.0..6.5m: 0.27..0.14 -> 0.473..0.245


@dataclass(frozen=True)
class RobotCapabilityProfile:
    """Resolved per-robot mechanical, power, vision, and spinning capability profile."""

    robot_id: str
    team: str
    role: str
    terrain_mode: TerrainMode
    post_barrel_terrain_mode: TerrainMode
    chassis_type: InfantryChassisType = "hp"
    launcher_type: InfantryLauncherType = "cooling"
    heavy_doctrine: HeavyDoctrine = "lob"
    vision_tier: VisionTier = "mid"
    anti_spin_hit_mult: float = 1.0
    non_spin_hit_mult: float = 1.0
    spin_tendency: float = 0.55  # 0..1 eagerness to toggle spin under pressure / combat
    base_power_w: float = 60.0
    base_speed_mps: float = 2.65

    def active_terrain_mode(self, *, barrel_mounted: bool = False) -> TerrainMode:
        if self.role == "hero_engineer" and barrel_mounted:
            return self.post_barrel_terrain_mode
        return self.terrain_mode

    def to_dict(self) -> Dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "team": self.team,
            "role": self.role,
            "terrain_mode": self.terrain_mode,
            "post_barrel_terrain_mode": self.post_barrel_terrain_mode,
            "chassis_type": self.chassis_type if self.role == "standard" else None,
            "launcher_type": self.launcher_type if self.role == "standard" else None,
            "heavy_doctrine": self.heavy_doctrine if self.role == "hero_engineer" else None,
            "vision_tier": self.vision_tier,
            "anti_spin_hit_mult": round(self.anti_spin_hit_mult, 3),
            "non_spin_hit_mult": round(self.non_spin_hit_mult, 3),
            "spin_tendency": round(self.spin_tendency, 3),
            "base_power_w": round(self.base_power_w, 1),
            "base_speed_mps": round(self.base_speed_mps, 3),
        }


@dataclass(frozen=True)
class TeamCapabilityProfile:
    """Resolved team-level capability profile."""

    team: str
    archetype: str
    vision_tier: VisionTier
    robots: Dict[str, RobotCapabilityProfile] = field(default_factory=dict)
    radar_tier: RadarTier = "mid"
    radar_acc_prob: float = 0.68
    radar_semi_prob: float = 0.18
    radar_double_vuln_prob: float = 0.75
    radar_double_vuln_delay_s: float = 8.0
    # V10 §5.7.4 Radar electromagnetic wave (info-wave + interference-wave key counter)
    # and empirical RMUC 2026 IMCA vs non-IMCA team calibration fields:
    empirical_source: str = "generic_v9"
    radar_has_info_wave: bool = False
    radar_parse_rate: float = 0.0
    radar_info_wave_uptime_l1: float = 0.96
    big_rune_activation_prob: float = 0.55
    big_rune_avg_ring: float = 4.5
    heavy_target_level: int = 3
    heavy_assembly_speed_mult: float = 1.0
    heavy_lob_acc_mult: float = 1.0
    dart_launch_prob: float = 0.80
    dart_rdmove_hit_prob: float = 0.30
    dart_stationary_hit_prob: float = 0.55
    dart_target_rdmove_prob: float = 0.28

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team": self.team,
            "archetype": self.archetype,
            "vision_tier": self.vision_tier,
            "empirical_source": self.empirical_source,
            "radar_tier": self.radar_tier,
            "radar_acc_prob": round(self.radar_acc_prob, 3),
            "radar_semi_prob": round(self.radar_semi_prob, 3),
            "radar_double_vuln_prob": round(self.radar_double_vuln_prob, 3),
            "radar_double_vuln_delay_s": round(self.radar_double_vuln_delay_s, 1),
            "radar_has_info_wave": bool(self.radar_has_info_wave),
            "radar_parse_rate": round(self.radar_parse_rate, 2),
            "big_rune_activation_prob": round(self.big_rune_activation_prob, 3),
            "big_rune_avg_ring": round(self.big_rune_avg_ring, 2),
            "heavy_target_level": int(self.heavy_target_level),
            "heavy_assembly_speed_mult": round(self.heavy_assembly_speed_mult, 3),
            "heavy_lob_acc_mult": round(self.heavy_lob_acc_mult, 3),
            "dart_launch_prob": round(self.dart_launch_prob, 3),
            "dart_rdmove_hit_prob": round(self.dart_rdmove_hit_prob, 3),
            "dart_stationary_hit_prob": round(self.dart_stationary_hit_prob, 3),
            "dart_target_rdmove_prob": round(self.dart_target_rdmove_prob, 3),
            "robots": {rid: prof.to_dict() for rid, prof in self.robots.items()},
        }


@dataclass(frozen=True)
class MatchCapabilityProfile:
    """Full seed-deterministic match capability profile for both teams."""

    seed: int
    teams: Dict[str, TeamCapabilityProfile]

    def robot(self, robot_id: str) -> RobotCapabilityProfile:
        team = "blue" if robot_id.startswith("blue_") else "red"
        return self.teams[team].robots[robot_id]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "teams": {t: tp.to_dict() for t, tp in self.teams.items()},
        }


def _sample_categorical(rng: np.random.Generator, items: Tuple[Tuple[Any, float], ...]) -> Any:
    total = sum(max(0.0, float(w)) for _, w in items)
    if total <= 0.0:
        return items[0][0]
    u = float(rng.random()) * total
    acc = 0.0
    for val, w in items:
        acc += max(0.0, float(w))
        if u <= acc:
            return val
    return items[-1][0]


def _derive_empirical_team_params(
    team: str,
    emp_rng: np.random.Generator,
) -> Dict[str, Any]:
    """Derive RMUC 2026 empirical team parameters:
      - Blue (our team): interpolated from official IMCA South Regional & National Finals records
        (70% National Finals regime, 30% South Regional regime, +/-8% match jitter), with upgraded
        Dart calibrated to RMUC 2026 random-moving-target hit rate.
      - Red (enemy team): empirical bootstrap over all 146 non-IMCA official RMUC 2026 records.
    """
    if team == "blue":
        south = IMCA_OFFICIAL_RECORDS["south_regional"]
        nat = IMCA_OFFICIAL_RECORDS["national_finals"]
        w_nat = float(emp_rng.uniform(0.65, 1.00)) if float(emp_rng.random()) < 0.70 else float(emp_rng.uniform(0.00, 0.55))
        jitter = lambda lo=0.92, hi=1.08: float(emp_rng.uniform(lo, hi))
        marker_s = ((1.0 - w_nat) * south[0] + w_nat * nat[0]) * jitter()
        parse_cnt = min(2.0, ((1.0 - w_nat) * south[1] + w_nat * nat[1]) * jitter(0.90, 1.05))
        inf_hit_pct = ((1.0 - w_nat) * south[3] + w_nat * nat[3]) * jitter()
        big_rune_act_pct = ((1.0 - w_nat) * south[4] + w_nat * nat[4]) * jitter()
        big_rune_ring = ((1.0 - w_nat) * south[5] + w_nat * nat[5]) * jitter()
        heavy_42_pct = ((1.0 - w_nat) * south[6] + w_nat * nat[6]) * jitter()
        heavy_snipe = ((1.0 - w_nat) * south[7] + w_nat * nat[7]) * jitter()
        heavy_asm_cnt = ((1.0 - w_nat) * south[8] + w_nat * nat[8]) * jitter()
        heavy_max_lv = 3
        sentry_hit_pct = ((1.0 - w_nat) * south[10] + w_nat * nat[10]) * jitter()

        # Small 8% match-day radar SDR hiccup so policy still practices no-info-wave fallback
        sdr_hiccup = float(emp_rng.random()) < 0.08
        if sdr_hiccup:
            radar_has_info_wave = False
            radar_parse_rate = 0.0
        else:
            radar_has_info_wave = True
            radar_parse_rate = float(np.clip(parse_cnt, 0.8, 2.0))

        # IMCA radar marking tier (occasional weak match for robustness, mostly mid/strong)
        if marker_s >= 900.0:
            r_tier: RadarTier = "strong"
            r_acc = float(np.clip(0.74 + 0.12 * min(1.0, (marker_s - 900.0) / 800.0), 0.72, 0.86))
            r_semi = 0.13
            r_dv_prob, r_dv_delay = 0.95, 2.0
        else:
            r_tier = "mid"
            r_acc = float(np.clip(0.62 + 0.12 * min(1.0, max(0.0, marker_s - 400.0) / 500.0), 0.58, 0.74))
            r_semi = 0.17
            r_dv_prob, r_dv_delay = 0.80, 6.0

        # Upgraded Blue Dart: RMUC 2026 random-moving-target hit rate (0.22..0.38, mean ~0.30)
        dart_launch_prob = 0.85
        dart_rdmove_hit = float(emp_rng.uniform(*RMUC2026_DART_RDMOVE_HIT_RATE_RANGE))
        dart_stat_hit = float(emp_rng.uniform(*RMUC2026_DART_STATIONARY_HIT_RATE_RANGE))
        dart_target_rdmove_prob = 0.55
        emp_source = "imca_mixed"
    else:
        idx = int(emp_rng.integers(0, len(NON_IMCA_OFFICIAL_RECORDS)))
        rec = NON_IMCA_OFFICIAL_RECORDS[idx]
        jitter = lambda lo=0.92, hi=1.08: float(emp_rng.uniform(lo, hi))
        marker_s = float(rec[0]) * jitter()
        parse_cnt = min(2.0, float(rec[1]) * jitter())
        inf_hit_pct = float(rec[3]) * jitter()
        big_rune_act_pct = float(rec[4]) * jitter()
        big_rune_ring = float(rec[5]) * jitter()
        heavy_42_pct = float(rec[6]) * jitter()
        heavy_snipe = float(rec[7]) * jitter()
        heavy_asm_cnt = float(rec[8]) * jitter()
        heavy_max_lv = int(rec[9])
        sentry_hit_pct = float(rec[10]) * jitter()
        dart_dmg = float(rec[11])
        dart_rdm = int(rec[12])
        dart_endm = int(rec[13])

        # Enemy radar marking from real marker_s
        if rec[0] <= 1.0:
            r_tier = "offline"
            r_acc, r_semi, r_dv_prob, r_dv_delay = RADAR_TIER_SPECS["offline"]
        elif marker_s < 300.0:
            r_tier = "weak"
            r_acc = float(np.clip(0.46 + 0.12 * (marker_s / 300.0), 0.45, 0.58))
            r_semi = 0.19
            r_dv_prob, r_dv_delay = 0.30, 16.0
        elif marker_s < 850.0:
            r_tier = "mid"
            r_acc = float(np.clip(0.58 + 0.14 * ((marker_s - 300.0) / 550.0), 0.58, 0.73))
            r_semi = 0.17
            r_dv_prob, r_dv_delay = 0.72, 8.0
        else:
            r_tier = "strong"
            r_acc = float(np.clip(0.73 + 0.13 * min(1.0, (marker_s - 850.0) / 1000.0), 0.73, 0.86))
            r_semi = 0.13
            r_dv_prob, r_dv_delay = 0.95, 2.5

        # Enemy SDR info-wave & interference key parsing (exact 50% empirical nonzero rate!)
        if rec[1] > 0.0:
            radar_has_info_wave = True
            radar_parse_rate = float(np.clip(parse_cnt, 0.15, 2.0))
        else:
            radar_has_info_wave = False
            radar_parse_rate = 0.0

        # Enemy Dart from empirical dart_dmg & dart_rdmove_cnt
        if dart_dmg <= 1.0:
            dart_launch_prob = 0.18
            dart_rdmove_hit = 0.08
            dart_stat_hit = 0.18
            dart_target_rdmove_prob = 0.05
        elif dart_rdm > 0 or dart_endm > 0:
            dart_launch_prob = 0.85
            rd_scale = min(1.0, (dart_rdm + dart_endm) / 15.0)
            dart_rdmove_hit = float(np.clip(0.20 + 0.22 * rd_scale, 0.20, 0.42))
            dart_stat_hit = float(np.clip(0.45 + 0.20 * rd_scale, 0.45, 0.65))
            dart_target_rdmove_prob = 0.55
        else:
            dart_launch_prob = float(np.clip(0.40 + 0.45 * min(1.0, dart_dmg / 250.0), 0.35, 0.85))
            dart_rdmove_hit = 0.12
            dart_stat_hit = float(np.clip(0.28 + 0.32 * min(1.0, dart_dmg / 300.0), 0.28, 0.60))
            dart_target_rdmove_prob = 0.12
        emp_source = f"non_imca_#{idx}"

    # Shared mapping from empirical combat/macro metrics to bounded physics multipliers
    inf_hit_mult = float(np.clip(inf_hit_pct / 23.5, 0.76, 1.24)) if inf_hit_pct > 1.0 else 0.82
    heavy_hit_mult = float(np.clip(heavy_42_pct / 10.2, 0.78, 1.24)) if heavy_42_pct > 0.5 else 0.82
    sentry_hit_mult = float(np.clip(sentry_hit_pct / 12.1, 0.80, 1.22)) if sentry_hit_pct > 1.0 else 0.85
    heavy_lob_acc_mult = float(np.clip(0.85 + 0.14 * min(3.0, heavy_snipe), 0.85, 1.28))

    big_rune_act_prob = float(np.clip(0.18 + 0.022 * big_rune_act_pct, 0.18, 0.90))
    big_rune_ring_val = float(np.clip(big_rune_ring, 2.5, 7.0)) if big_rune_ring > 0.5 else 3.0

    # Heavy assembly speed & target level (non-IMCA can stop at L2/L1 early ~15% when max_lv <= 2)
    if heavy_max_lv <= 1:
        h_target_lv = 2 if float(emp_rng.random()) < 0.65 else 3
    elif heavy_max_lv == 2:
        h_target_lv = 2 if float(emp_rng.random()) < 0.35 else 3
    else:
        h_target_lv = 3
    # Faster assembly if eaAssembleSuccCnt is high (~2.5-4.0 -> 1.05..1.20x speed), slower if low (~0.5-1.5 -> 0.82..0.95x)
    h_asm_speed = float(np.clip(0.82 + 0.11 * heavy_asm_cnt, 0.80, 1.22))

    return {
        "empirical_source": emp_source,
        "radar_tier": r_tier,
        "radar_acc_prob": r_acc,
        "radar_semi_prob": r_semi,
        "radar_double_vuln_prob": r_dv_prob,
        "radar_double_vuln_delay_s": r_dv_delay,
        "radar_has_info_wave": radar_has_info_wave,
        "radar_parse_rate": radar_parse_rate,
        "inf_hit_mult": inf_hit_mult,
        "heavy_hit_mult": heavy_hit_mult,
        "sentry_hit_mult": sentry_hit_mult,
        "heavy_lob_acc_mult": heavy_lob_acc_mult,
        "big_rune_activation_prob": big_rune_act_prob,
        "big_rune_avg_ring": big_rune_ring_val,
        "heavy_target_level": h_target_lv,
        "heavy_assembly_speed_mult": h_asm_speed,
        "dart_launch_prob": dart_launch_prob,
        "dart_rdmove_hit_prob": dart_rdmove_hit,
        "dart_stationary_hit_prob": dart_stat_hit,
        "dart_target_rdmove_prob": dart_target_rdmove_prob,
    }


def sample_match_capability_profiles(
    seed: int,
    prior: CapabilityPriorConfig | None = None,
    *,
    domain_randomization: bool = False,
    enable_second_infantry: bool = True,
    enemy_sentry_stairs_prob_override: float | None = None,
    enemy_sentry_bumpy_prob_override: float | None = None,
    heavy_lob_prob_override: float | None = None,
    blue_archetype_override: str | None = None,
    red_archetype_override: str | None = None,
    use_empirical_imca_split: bool = False,
    upgrade_blue_sentry_2027: bool = False,
) -> MatchCapabilityProfile:
    """Deterministically sample a complete MatchCapabilityProfile from `seed` and `prior`."""
    p = prior if prior is not None else CapabilityPriorConfig()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9409]))
    radar_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9474]))
    emp_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9511])) if use_empirical_imca_split else None

    enemy_sentry_p = (
        float(enemy_sentry_stairs_prob_override)
        if enemy_sentry_stairs_prob_override is not None
        else float(p.enemy_sentry_stairs_prob)
    )
    enemy_sentry_bumpy_p = (
        float(enemy_sentry_bumpy_prob_override)
        if enemy_sentry_bumpy_prob_override is not None
        else float(p.enemy_sentry_bumpy_prob)
    )
    heavy_lob_p = (
        float(heavy_lob_prob_override)
        if heavy_lob_prob_override is not None
        else float(p.heavy_lob_doctrine_prob)
    )

    vision_choices: Tuple[Tuple[VisionTier, float], ...] = (
        ("weak", p.vision_weak_prob),
        ("mid", p.vision_mid_prob),
        ("strong", p.vision_strong_prob),
    )
    inf_terrain_choices: Tuple[Tuple[TerrainMode, float], ...] = (
        ("all_terrain", p.infantry_all_terrain_prob),
        ("tunnel_only", p.infantry_tunnel_only_prob),
        ("stairs_only", p.infantry_stairs_only_prob),
    )

    teams_out: Dict[str, TeamCapabilityProfile] = {}
    for team in ("blue", "red"):
        arch_override = blue_archetype_override if team == "blue" else red_archetype_override
        archetype = (
            str(arch_override)
            if arch_override is not None
            else str(TEAM_ARCHETYPES_POOL[int(rng.integers(0, len(TEAM_ARCHETYPES_POOL)))])
        )
        team_vision: VisionTier = _sample_categorical(rng, vision_choices)
        base_anti, base_non = VISION_TIER_MULTIPLIERS[team_vision]
        radar_choices = (
            ("offline", p.radar_offline_prob),
            ("weak", p.radar_weak_prob),
            ("mid", p.radar_mid_prob),
            ("strong", p.radar_strong_prob),
        )
        team_radar_tier: RadarTier = _sample_categorical(radar_rng, radar_choices)
        r_acc, r_semi, r_dv_prob, r_dv_delay = RADAR_TIER_SPECS[team_radar_tier]
        emp = _derive_empirical_team_params(team, emp_rng) if emp_rng is not None else None
        if emp is not None:
            team_radar_tier = emp["radar_tier"]
            r_acc = float(emp["radar_acc_prob"])
            r_semi = float(emp["radar_semi_prob"])
            r_dv_prob = float(emp["radar_double_vuln_prob"])
            r_dv_delay = float(emp["radar_double_vuln_delay_s"])

        robots_out: Dict[str, RobotCapabilityProfile] = {}

        # 1) Sentry
        sentry_id = f"{team}_sentry"
        if team == "blue":
            s_terrain: TerrainMode = "tunnel_only"
            if p.anchor_blue_sentry_vision:
                jitter = (
                    float(rng.uniform(-p.blue_sentry_vision_dr_jitter, p.blue_sentry_vision_dr_jitter))
                    if domain_randomization
                    else 0.0
                )
                s_base_scale = float(emp["sentry_hit_mult"]) if emp is not None else 1.0
                if upgrade_blue_sentry_2027:
                    # V11 upgraded IMCA 2026->2027 progression band: stronger fire control & anti-spin vision,
                    # randomized across [1.06x, 1.24x] so the policy works both now and on upgraded 2027 hardware.
                    up_boost = float(rng.uniform(1.06, 1.24))
                    s_anti = float(np.clip(p.blue_sentry_anti_spin_mult * s_base_scale * up_boost * (1.0 + jitter), 1.02, 1.32))
                    s_non = float(np.clip(p.blue_sentry_non_spin_mult * s_base_scale * (0.96 * up_boost) * (1.0 + jitter), 1.00, 1.28))
                    s_vision: VisionTier = "strong"
                else:
                    s_anti = max(0.5, p.blue_sentry_anti_spin_mult * s_base_scale * (1.0 + jitter))
                    s_non = max(0.5, p.blue_sentry_non_spin_mult * s_base_scale * (1.0 + jitter))
                    s_vision = "mid"
            else:
                s_anti, s_non, s_vision = base_anti, base_non, team_vision
        else:
            u_sentry = float(rng.random())
            if u_sentry < enemy_sentry_p:
                s_terrain = "stairs_only"
            elif u_sentry < enemy_sentry_p + enemy_sentry_bumpy_p:
                s_terrain = "bumpy_only"
            else:
                s_terrain = "tunnel_only"
            if emp is not None:
                s_anti = float(emp["sentry_hit_mult"] * rng.uniform(0.95, 1.05))
                s_non = float(min(1.25, emp["sentry_hit_mult"] * 1.02) * rng.uniform(0.95, 1.05))
            else:
                s_anti = float(base_anti * rng.uniform(0.95, 1.05))
                s_non = float(base_non * rng.uniform(0.95, 1.05))
            s_vision = team_vision

        _, s_pow, _, _ = SENTRY_AUTO_SPEC
        robots_out[sentry_id] = RobotCapabilityProfile(
            robot_id=sentry_id,
            team=team,
            role="sentry",
            terrain_mode=s_terrain,
            post_barrel_terrain_mode=s_terrain,
            vision_tier=s_vision,
            anti_spin_hit_mult=s_anti,
            non_spin_hit_mult=s_non,
            spin_tendency=float(rng.uniform(0.35, 0.85)),
            base_power_w=s_pow,
            base_speed_mps=estimate_speed_from_power_w("sentry", s_pow),
        )

        # 2) Heavy Robot (two mutually exclusive builds):
        #    - 35%: pre-barrel `tunnel_only` -> post-barrel `flat_only` (no tunnels, no stairs)
        #    - 65%: pre-barrel `stairs_only` -> post-barrel `stairs_only` (incl. 3-step stairs, no tunnels)
        he_id = f"{team}_hero_engineer"
        he_pre_terrain: TerrainMode = (
            "tunnel_only" if (float(rng.random()) < p.heavy_pre_barrel_tunnel_prob) else "stairs_only"
        )
        he_post_terrain: TerrainMode = "flat_only" if he_pre_terrain == "tunnel_only" else "stairs_only"
        he_doctrine: HeavyDoctrine = "lob" if (float(rng.random()) < heavy_lob_p) else "frontline"
        _, he_pow = HEAVY_STAGE_TABLE[0]
        he_anti_base = float(emp["heavy_hit_mult"]) if emp is not None else base_anti
        he_non_base = float(min(1.25, emp["heavy_hit_mult"] * 1.02)) if emp is not None else base_non
        robots_out[he_id] = RobotCapabilityProfile(
            robot_id=he_id,
            team=team,
            role="hero_engineer",
            terrain_mode=he_pre_terrain,
            post_barrel_terrain_mode=he_post_terrain,
            heavy_doctrine=he_doctrine,
            vision_tier=team_vision,
            anti_spin_hit_mult=float(he_anti_base * rng.uniform(0.95, 1.05)),
            non_spin_hit_mult=float(he_non_base * rng.uniform(0.95, 1.05)),
            spin_tendency=float(rng.uniform(0.25, 0.65)),
            base_power_w=he_pow,
            base_speed_mps=estimate_speed_from_power_w("hero_engineer", he_pow),
        )

        # 3) Infantry 1 & 2:
        #    - Blue (our team): 10% both `tunnel_only`, 90% one `tunnel_only` + one `stairs_only`
        #    - Red (enemy): each sampled independently from `inf_terrain_choices`
        inf_ids = (f"{team}_standard", f"{team}_standard_2") if enable_second_infantry else (f"{team}_standard",)
        if team == "blue" and len(inf_ids) == 2:
            if float(rng.random()) < p.blue_infantry_both_tunnel_prob:
                blue_inf_terrains: Tuple[TerrainMode, ...] = ("tunnel_only", "tunnel_only")
            else:
                blue_inf_terrains = (
                    ("tunnel_only", "stairs_only")
                    if float(rng.random()) < 0.5
                    else ("stairs_only", "tunnel_only")
                )
        elif team == "blue":
            blue_inf_terrains = ("tunnel_only",)
        else:
            blue_inf_terrains = ()
        inf_anti_base = float(emp["inf_hit_mult"]) if emp is not None else base_anti
        inf_non_base = float(min(1.25, emp["inf_hit_mult"] * 1.02)) if emp is not None else base_non
        for inf_idx, inf_id in enumerate(inf_ids):
            inf_terrain: TerrainMode = (
                blue_inf_terrains[inf_idx] if team == "blue" else _sample_categorical(rng, inf_terrain_choices)
            )
            chassis: InfantryChassisType = (
                "power" if (float(rng.random()) < p.infantry_chassis_power_prob) else "hp"
            )
            launcher: InfantryLauncherType = (
                "burst" if (float(rng.random()) < p.infantry_launcher_burst_prob) else "cooling"
            )
            lv1 = infantry_stats_for_level(chassis, launcher, level=1)
            robots_out[inf_id] = RobotCapabilityProfile(
                robot_id=inf_id,
                team=team,
                role="standard",
                terrain_mode=inf_terrain,
                post_barrel_terrain_mode=inf_terrain,
                chassis_type=chassis,
                launcher_type=launcher,
                vision_tier=team_vision,
                anti_spin_hit_mult=float(inf_anti_base * rng.uniform(0.94, 1.06)),
                non_spin_hit_mult=float(inf_non_base * rng.uniform(0.94, 1.06)),
                spin_tendency=float(rng.uniform(0.25, 0.85)),
                base_power_w=lv1["chassis_power_w"],
                base_speed_mps=lv1["speed_mps"],
            )

        teams_out[team] = TeamCapabilityProfile(
            team=team,
            archetype=archetype,
            vision_tier=team_vision,
            robots=robots_out,
            radar_tier=team_radar_tier,
            radar_acc_prob=r_acc,
            radar_semi_prob=r_semi,
            radar_double_vuln_prob=r_dv_prob,
            radar_double_vuln_delay_s=r_dv_delay,
            empirical_source=str(emp["empirical_source"]) if emp is not None else "generic_v9",
            radar_has_info_wave=bool(emp["radar_has_info_wave"]) if emp is not None else False,
            radar_parse_rate=float(emp["radar_parse_rate"]) if emp is not None else 0.0,
            big_rune_activation_prob=float(emp["big_rune_activation_prob"]) if emp is not None else 0.55,
            big_rune_avg_ring=float(emp["big_rune_avg_ring"]) if emp is not None else 4.5,
            heavy_target_level=int(emp["heavy_target_level"]) if emp is not None else 3,
            heavy_assembly_speed_mult=float(emp["heavy_assembly_speed_mult"]) if emp is not None else 1.0,
            heavy_lob_acc_mult=float(emp["heavy_lob_acc_mult"]) if emp is not None else 1.0,
            dart_launch_prob=float(emp["dart_launch_prob"]) if emp is not None else 0.80,
            dart_rdmove_hit_prob=float(emp["dart_rdmove_hit_prob"]) if emp is not None else 0.30,
            dart_stationary_hit_prob=float(emp["dart_stationary_hit_prob"]) if emp is not None else 0.55,
            dart_target_rdmove_prob=float(emp["dart_target_rdmove_prob"]) if emp is not None else 0.28,
        )

    return MatchCapabilityProfile(seed=int(seed), teams=teams_out)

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


def estimate_speed_from_power_w(role: str, power_w: float) -> float:
    """Rough physical cruise-speed estimate (m/s) from official RMUC 2027 chassis power limit (W).

    Uses sublinear drivetrain scaling `v = v_base * (P / P_ref)^0.45` accounting for chassis mass:
      - Infantry (`standard`, ~12-15 kg): P_ref=60W -> 2.65 m/s (45W->2.33, 60W->2.65, 80W->3.02, 100W->3.34)
      - Sentry   (`sentry`,   ~18-22 kg): P_ref=100W -> 3.00 m/s
      - Heavy    (`hero_engineer`, ~24-28 kg): P_ref=50W -> 1.95 m/s
    """
    p = max(25.0, min(200.0, float(power_w)))
    if role == "hero_engineer":
        v_base, p_ref = 1.95, 50.0
    elif role == "sentry":
        v_base, p_ref = 3.00, 100.0
    else:
        v_base, p_ref = 2.65, 60.0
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team": self.team,
            "archetype": self.archetype,
            "vision_tier": self.vision_tier,
            "radar_tier": self.radar_tier,
            "radar_acc_prob": round(self.radar_acc_prob, 3),
            "radar_semi_prob": round(self.radar_semi_prob, 3),
            "radar_double_vuln_prob": round(self.radar_double_vuln_prob, 3),
            "radar_double_vuln_delay_s": round(self.radar_double_vuln_delay_s, 1),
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
) -> MatchCapabilityProfile:
    """Deterministically sample a complete MatchCapabilityProfile from `seed` and `prior`."""
    p = prior if prior is not None else CapabilityPriorConfig()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9409]))
    radar_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 9474]))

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
                s_anti = max(0.5, p.blue_sentry_anti_spin_mult * (1.0 + jitter))
                s_non = max(0.5, p.blue_sentry_non_spin_mult * (1.0 + jitter))
                s_vision: VisionTier = "mid"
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
        robots_out[he_id] = RobotCapabilityProfile(
            robot_id=he_id,
            team=team,
            role="hero_engineer",
            terrain_mode=he_pre_terrain,
            post_barrel_terrain_mode=he_post_terrain,
            heavy_doctrine=he_doctrine,
            vision_tier=team_vision,
            anti_spin_hit_mult=float(base_anti * rng.uniform(0.95, 1.05)),
            non_spin_hit_mult=float(base_non * rng.uniform(0.95, 1.05)),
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
                anti_spin_hit_mult=float(base_anti * rng.uniform(0.94, 1.06)),
                non_spin_hit_mult=float(base_non * rng.uniform(0.94, 1.06)),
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
        )

    return MatchCapabilityProfile(seed=int(seed), teams=teams_out)

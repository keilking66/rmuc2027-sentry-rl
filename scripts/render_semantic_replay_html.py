"""Run a real RMUC 2027 2.5D CAD match with SemanticQueue + Policy and export an interactive HTML replay.

Shows:
  - Real SemanticQueue task order (active / completed / waiting / event-inserted)
  - Real robot HP & alive status (Blue/Red Sentry, Heavy, Standard 1 & 2)
  - Real building HP (Blue/Red Outpost & Base)
  - Real 2D arena map with live robot positions and model-output waypoint goal_xy_m
  - Timeline scrubber, play/pause, speed selector (1x/5x/15x), and jump-to-event list
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rmuc2027_sim.deploy_adapter import (
    OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    SentryPolicyAdapter,
)
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction
from rmuc2027_sim.opponents import make_opponent

ROOT = Path(__file__).resolve().parent.parent

HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RMUC 2027 正式仿真 · 语义任务队列与点位控制回放</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1360px;padding:20px;background:#0e141b;color:#eef4fa;font:14px/1.55 system-ui,sans-serif;--mint:#5ce1b8;--blue:#4ea8ff;--red:#ff6b6b;--gold:#ffd166;--line:#283442}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:24px;margin:2px 0 8px}h2{font-size:15px;margin:0 0 10px;color:#c9d8e6}
small,.muted{color:#8fa3b8}code,.mono{font-family:monospace}
.clock{font:700 28px monospace;color:var(--mint)}
section{background:#17202b;border:1px solid var(--line);border-radius:14px;padding:16px}
.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-top:14px}
button,select{font:inherit;border:1px solid #3c4d60;padding:6px 12px;background:#212e3c;color:inherit;border-radius:8px;cursor:pointer}
button:hover,select:hover{border-color:var(--mint)}#play{background:var(--mint);color:#0b241d;font-weight:700;min-width:86px}
input[type=range]{width:100%;accent-color:var(--mint);margin-top:12px}
canvas{width:100%;height:auto;background:#0b1016;border:1px solid var(--line);border-radius:10px;display:block}
.task{display:flex;align-items:center;gap:10px;padding:10px 12px;margin:7px 0;border:1px solid var(--line);border-radius:10px}
.task.active{background:#12342c;border-color:var(--mint);color:var(--mint)}
.task.completed{opacity:.65}.task .badge{margin-left:auto;font-size:12px;padding:2px 8px;border-radius:999px;background:#22303e}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:10px}
.card{background:#101720;border:1px solid #222e3a;border-radius:9px;padding:9px 11px}
.card b{font-size:16px;display:block}
progress{width:100%;height:7px;accent-color:var(--mint)}.redbar{accent-color:var(--red)}
.events{max-height:220px;overflow:auto}.evbtn{display:flex;gap:10px;width:100%;text-align:left;background:transparent;border:1px solid transparent;padding:7px 9px;margin:3px 0}
.evbtn:hover,.evbtn.sel{background:#233142;border-color:#445a72}.evbtn time{color:var(--mint);font-family:monospace;white-space:nowrap}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin-right:6px;background:#223140}
.ok{color:#5ce1b8}.warn{color:#ffd166}
</style></head><body>
<header>
  <div><small class="mono" style="color:var(--mint)">RMUC 2027 2.5D CAD 正式仿真 · 语义队列 → 模型 → 点位控制</small>
  <h1>语义任务队列与哨兵点位控制回放</h1>
  <small id="meta"></small></div>
  <div><span class="clock" id="clock">00:00.0</span> <small id="dur"></small></div>
</header>

<section style="margin-top:10px">
  <div class="row">
    <div class="row"><button id="play">▶ 播放</button><button id="prev">上一切换</button><button id="next">下一切换</button><button id="reset">回到开局</button></div>
    <div class="row"><span id="cmdBadge" class="pill"></span><select id="speed"><option value="1">1×</option><option value="5" selected>5×</option><option value="15">15×</option></select></div>
  </div>
  <input id="seek" type="range" min="0" max="1" value="0">
</section>

<div class="grid">
  <div style="display:flex;flex-direction:column;gap:14px">
    <section>
      <div class="row"><h2>2.5D 赛场俯视与模型输出点位</h2><small>绿虚线 = 蓝哨兵当前模型目标点位 goal_xy_m</small></div>
      <canvas id="map" width="700" height="375"></canvas>
      <div class="row" style="margin-top:8px"><small id="actionInfo" class="mono"></small><small id="scoreInfo" class="mono"></small></div>
    </section>
    <section>
      <div class="row"><h2>雷达语义任务队列（按顺序执行 / 支持事件插队）</h2><small id="qStatus" class="mono"></small></div>
      <div id="queue"></div>
    </section>
  </div>
  <div style="display:flex;flex-direction:column;gap:14px">
    <section>
      <h2>双方建筑与核心机器人血量</h2>
      <div class="stats" id="stats"></div>
    </section>
    <section>
      <div class="row"><h2>队列切换与战场事件（点击跳转）</h2><small id="evCount"></small></div>
      <div class="events" id="events"></div>
    </section>
  </div>
</div>

<script>
const DATA = __REPLAY_JSON__;
const $=id=>document.getElementById(id);
const frames=DATA.frames;
const switchIdxs=DATA.switch_indices;
$('seek').max=Math.max(0,frames.length-1);
$('dur').textContent='/ '+DATA.duration_s.toFixed(1)+'s';
$('meta').textContent=`种子 ${DATA.seed} · 对手 ${DATA.opponent} · 模型 ${DATA.model_name} · 听指挥率 ${(DATA.cmd_acc*100).toFixed(1)}% · 禁区违规 ${DATA.violations}`;
$('evCount').textContent=`共 ${switchIdxs.length} 次关键事件`;

const evBox=$('events');
switchIdxs.forEach((fi,k)=>{
  const f=frames[fi];
  const b=document.createElement('button');
  b.className='evbtn';
  b.innerHTML=`<time>${f.t.toFixed(1)}s</time><div><b>${f.event_label}</b><br><small>${f.item_id||'fallback'} (${f.ctx?f.ctx.tactic+'/'+f.ctx.priority+'/'+f.ctx.aggression:'none'})</small></div>`;
  b.onclick=()=>{pause();cur=fi;render();};
  evBox.append(b);
});

const ctx2d=$('map').getContext('2d');
const [XMIN,XMAX,YMIN,YMAX]=DATA.bounds;
const toPx=(x,y)=>[(x-XMIN)/(XMAX-XMIN)*700, 375-(y-YMIN)/(YMAX-YMIN)*375];

let cur=0,playing=false,raf=0,lastTs=0;
function render(){
  const f=frames[cur];
  $('seek').value=cur;
  const mm=String(Math.floor(f.t/60)).padStart(2,'0');
  const ss=(f.t%60).toFixed(1).padStart(4,'0');
  $('clock').textContent=`${mm}:${ss}`;
  $('qStatus').textContent=`gen=${f.gen} · status=${f.q_status}`;
  $('cmdBadge').textContent=f.aligned?'✓ 符合雷达语义':'• 自主权衡';
  $('cmdBadge').className='pill '+(f.aligned?'ok':'warn');
  $('actionInfo').textContent=`动作: ${f.action_name} | 目标点位: (${f.goal[0].toFixed(2)}, ${f.goal[1].toFixed(2)}) | 偏移: (${f.offset[0].toFixed(2)}, ${f.offset[1].toFixed(2)})`;
  $('scoreInfo').textContent=`控图 蓝 ${f.b_ctrl.toFixed(1)} : 红 ${f.r_ctrl.toFixed(1)} | 符 蓝${f.b_rune?'✓':'-'} 红${f.r_rune?'✓':'-'}`;

  $('queue').innerHTML=f.queue_items.map((it,idx)=>{
    const st=it.state==='active'?'执行中':it.state==='completed'?'已完成':'待执行';
    return `<div class="task ${it.state}"><b>${idx+1}. ${it.item_id}</b><small class="mono">${it.tactic} / ${it.priority} / ${it.aggression}</small><span class="badge">${st}</span></div>`;
  }).join('');

  const cards=[
    ['蓝方基地',f.b_base,10000,false],['红方基地',f.r_base,10000,true],
    ['蓝方前哨站',f.b_outpost,1000,false],['红方前哨站',f.r_outpost,1000,true],
    ['蓝方哨兵',f.robots.blue_sentry.hp,400,false],['红方哨兵',f.robots.red_sentry.hp,400,true],
    ['蓝方重装',f.robots.blue_hero_engineer.hp,400,false],['红方重装',f.robots.red_hero_engineer.hp,400,true],
  ];
  $('stats').innerHTML=cards.map(([n,v,m,isRed])=>`<div class="card"><small>${n}</small><b>${v.toFixed(0)} / ${m}</b><progress class="${isRed?'redbar':''}" max="${m}" value="${v}"></progress></div>`).join('');

  ctx2d.clearRect(0,0,700,375);
  ctx2d.strokeStyle='#1f2c3a';ctx2d.lineWidth=1;
  for(let gx=1;gx<7;gx++){ctx2d.beginPath();ctx2d.moveTo(gx*100,0);ctx2d.lineTo(gx*100,375);ctx2d.stroke();}
  ctx2d.beginPath();ctx2d.moveTo(0,187.5);ctx2d.lineTo(700,187.5);ctx2d.stroke();

  // Blue sentry goal line
  const bs=f.robots.blue_sentry;
  if(bs.alive){
    const [bx,by]=toPx(bs.x,bs.y), [gx,gy]=toPx(f.goal[0],f.goal[1]);
    ctx2d.save();ctx2d.setLineDash([5,4]);ctx2d.strokeStyle='#5ce1b8';ctx2d.lineWidth=2;
    ctx2d.beginPath();ctx2d.moveTo(bx,by);ctx2d.lineTo(gx,gy);ctx2d.stroke();ctx2d.restore();
    ctx2d.strokeStyle='#5ce1b8';ctx2d.beginPath();ctx2d.arc(gx,gy,6,0,Math.PI*2);ctx2d.stroke();
  }
  for(const [rid,r] of Object.entries(f.robots)){
    const [px,py]=toPx(r.x,r.y);
    ctx2d.fillStyle=r.alive?(rid.startsWith('blue')?'#4ea8ff':'#ff6b6b'):'#556270';
    ctx2d.beginPath();ctx2d.arc(px,py,rid.includes('sentry')?8:5,0,Math.PI*2);ctx2d.fill();
    ctx2d.fillStyle='#dce8f4';ctx2d.font='11px monospace';
    const tag=rid.replace('blue_','B:').replace('red_','R:').replace('hero_engineer','H').replace('sentry','S').replace('standard_2','I2').replace('standard','I1');
    ctx2d.fillText(tag,px+9,py+4);
  }
}

function pause(){playing=false;cancelAnimationFrame(raf);$('play').textContent='▶ 播放';}
$('seek').oninput=e=>{pause();cur=Number(e.target.value);render();};
$('reset').onclick=()=>{pause();cur=0;render();};
$('prev').onclick=()=>{pause();const prev=[...switchIdxs].reverse().find(i=>i<cur);if(prev!==undefined){cur=prev;render();}};
$('next').onclick=()=>{pause();const next=switchIdxs.find(i=>i>cur);if(next!==undefined){cur=next;render();}};
$('play').onclick=()=>{
  if(playing)return pause();
  if(cur>=frames.length-1)cur=0;
  playing=true;$('play').textContent='Ⅱ 暂停';lastTs=performance.now();
  function loop(now){
    const dt=(now-lastTs)/1000*Number($('speed').value);
    if(dt>=0.45){cur=Math.min(frames.length-1,cur+Math.max(1,Math.floor(dt/0.5)));lastTs=now;render();}
    if(cur>=frames.length-1)pause();else raf=requestAnimationFrame(loop);
  }
  raf=requestAnimationFrame(loop);
};
render();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real RMUC 2027 SemanticQueue + Model replay HTML")
    parser.add_argument("--model", type=str, required=True, help="Path to V6 hybrid checkpoint or TorchScript")
    parser.add_argument("--out", type=str, default="/home/zwz666/桌面/RMUC2027_V6_语义队列与点位回放.html")
    parser.add_argument("--seed", type=int, default=221004)
    parser.add_argument("--opponent", type=str, default="kite")
    parser.add_argument("--max-steps", type=int, default=600)
    args = parser.parse_args()

    cfg = MatchConfig(
        domain_randomization=False,
        enable_second_infantry=True,
        opening_rune_probability=0.90,
        enable_semantic_queue=True,
    )
    env = RMUC2027SentryEnv(config=cfg, opponent_policy=make_opponent(args.opponent), seed=args.seed)
    adapter = SentryPolicyAdapter(args.model, team="blue", arena=env.arena, config=cfg, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    obs, info = env.reset(seed=args.seed)

    frames: List[Dict[str, Any]] = []
    switch_indices: List[int] = [0]
    aligned_cnt = 0
    total_cnt = 0
    last_item = info.get("semantic_item_id")

    def capture(act_name: str, offset: List[float], aligned: bool, event_label: str) -> None:
        snap = env.get_semantic_queue_snapshot("blue") or {}
        frames.append(
            {
                "t": round(env.match_time_s, 2),
                "item_id": snap.get("current_item_id"),
                "ctx": snap.get("current_context"),
                "gen": snap.get("generation", 0),
                "q_status": snap.get("status", "unknown"),
                "queue_items": [
                    {
                        "item_id": it["item_id"],
                        "tactic": it["tactical_context"]["tactic"],
                        "priority": it["tactical_context"]["priority"],
                        "aggression": it["tactical_context"]["aggression"],
                        "state": it["state"],
                    }
                    for it in snap.get("items", [])
                ],
                "action_name": act_name,
                "goal": [round(float(x), 3) for x in env.robots["blue_sentry"].target_xy],
                "offset": [round(float(offset[0]), 2), round(float(offset[1]), 2)],
                "aligned": aligned,
                "b_ctrl": round(env.blue_control_score, 1),
                "r_ctrl": round(env.red_control_score, 1),
                "b_base": round(env.blue_base_hp, 1),
                "r_base": round(env.red_base_hp, 1),
                "b_outpost": round(env.blue_outpost_hp, 1),
                "r_outpost": round(env.red_outpost_hp, 1),
                "b_rune": bool(env.rune_buff_remaining_s.get("blue", 0.0) > 0.0),
                "r_rune": bool(env.rune_buff_remaining_s.get("red", 0.0) > 0.0),
                "robots": {
                    rid: {"x": round(r.x, 3), "y": round(r.y, 3), "hp": round(r.hp, 1), "alive": bool(r.alive)}
                    for rid, r in env.robots.items()
                },
                "event_label": event_label,
            }
        )

    capture("INIT", [0.0, 0.0], True, "开局初始化")
    for _ in range(args.max_steps):
        act_id, (dx_n, dy_n) = adapter.predict_action_and_offset(obs)
        obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
        total_cnt += 1
        aligned = bool(info.get("semantic_aligned", False))
        aligned_cnt += int(aligned)
        cur_item = info.get("semantic_item_id")
        ev_label = ""
        if cur_item != last_item:
            ev_label = f"队列切换 → {cur_item or 'fallback'}"
            switch_indices.append(len(frames))
            last_item = cur_item
        elif term or trunc:
            ev_label = "终局结束"
            switch_indices.append(len(frames))
        capture(TacticalAction(act_id).name, [dx_n, dy_n], aligned, ev_label)
        if term or trunc:
            break

    bounds = [
        float(getattr(env.arena, "x_min", 0.0)),
        float(getattr(env.arena, "x_max", 28.0)),
        float(getattr(env.arena, "y_min", 0.0)),
        float(getattr(env.arena, "y_max", 15.0)),
    ]
    payload = {
        "seed": args.seed,
        "opponent": args.opponent,
        "model_name": Path(args.model).name,
        "duration_s": round(env.match_time_s, 2),
        "cmd_acc": aligned_cnt / max(1, total_cnt),
        "violations": int(env.restricted_zone_violations),
        "bounds": bounds,
        "switch_indices": switch_indices,
        "frames": frames,
    }
    html = HTML_TEMPLATE.replace("__REPLAY_JSON__", json.dumps(payload, ensure_ascii=False))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Exported replay HTML to {out_path} ({len(frames)} frames, {len(switch_indices)} events, cmd_acc={payload['cmd_acc']:.1%})")


if __name__ == "__main__":
    main()

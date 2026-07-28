from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List
from collections import defaultdict, deque

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  
from matplotlib.patches import Rectangle  

# ----------------------------------------------------------------------------
# Global constants & geom helpers --------------------------------------------
# ----------------------------------------------------------------------------
EPS             = 1e-2
BUFFER_DIS_Z = 0.01
BUFFER_DIS      = 0.1
NEAR_THRESH     = 2.0
FAR_THRESH      = 8.0
ALIGN_EPS       = 0.5


ROT_CANDS       = (0, 90, 180, 270, 10, 20, 30, 40, 50, 60, 120, 150, 210, 240, 300, 330)

UNIT_VEC = {
    θ: np.array([math.sin(math.radians(θ)), -math.cos(math.radians(θ))])
    for θ in ROT_CANDS
}

CLEARANCE = 0.001

CLEARANCE_FOR_OVERLAP = 0.01

relation_priority = {
    'on': 1,
    'above': 2,
    'left of': 3,
    'right of': 4,
    'in front of': 5,
    'behind': 6,
    'side of': 7,
    'near': 8,
    'far': 9,
    'face to': 10
}

class FirstSolutionFound(Exception):
    pass

@dataclass
class Item:
    id: str
    l: float
    w: float
    h: float
    init: Tuple[float, float, float]
    rotation: int

@dataclass
class Constraint:
    type: str
    relation: str
    source: str
    target: str

# ----------------------------------------------------------------------------
# Utility funcs
# ----------------------------------------------------------------------------

def _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    
    d = (p2[:2] - p1[:2]).astype(float)
    
    th1 = np.deg2rad(r1_deg)
    e1 = np.array([np.cos(th1), np.sin(th1)])
    e2 = np.array([-np.sin(th1), np.cos(th1)])

    th2 = np.deg2rad(r2_deg)
    f1 = np.array([np.cos(th2), np.sin(th2)])
    f2 = np.array([-np.sin(th2), np.cos(th2)])

    axes = [e1, e2, f1, f2]

    a1, b1 = l1 / 2.0, w1 / 2.0
    a2, b2 = l2 / 2.0, w2 / 2.0
    
    for axis in axes:
        axis = axis / np.linalg.norm(axis)
        dist = abs(np.dot(d, axis))

        rA = a1 * abs(np.dot(e1, axis)) + b1 * abs(np.dot(e2, axis))
        rB = a2 * abs(np.dot(f1, axis)) + b2 * abs(np.dot(f2, axis))
        if dist > (rA + rB + clearance):
            return False
    return True

def bbox_overlap_with_rotation(p1, p2,
                               l1, w1, h1,
                               l2, w2, h2,
                               r1_deg, r2_deg,
                               clearance: float = CLEARANCE_FOR_OVERLAP) -> bool:
    if abs(p1[2] - p2[2]) > (h1 + h2) / 2.0:
        return False
    return _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance)


def visualize_scene(scene: dict, out_png: Path, arrow_scale: float = 0.5):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect("equal"); ax.grid(True, ls="--", lw=0.4)
    ax.set_xlabel("X"); ax.set_ylabel("Y")

    base = np.array([0.0, -1.0])
    rot2d = lambda v, t: v @ [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]

    for it in scene["items"]:
        x, y = it["position"]["x"], it["position"]["y"]
        w0, h0 = it["size"]["x"], it["size"]["y"]
        rot = int(round(it["rotation"]["z"])) % 360
        w_plot, h_plot = (w0, h0) if rot % 180 == 0 else (h0, w0)
        ax.add_patch(Rectangle((x - w_plot/2, y - h_plot/2),
                               w_plot, h_plot,
                               edgecolor="black", facecolor="none"))
        ax.text(x, y, it["id"], ha="center", va="center", fontsize=8)

        d = rot2d(base, math.radians(rot)) * arrow_scale
        ax.arrow(x, y, d[0], d[1], head_width=arrow_scale*0.1,
                 head_length=arrow_scale*0.2, fc="orange", ec="orange")
    ax.set_title("Layout (top‑down)")
    plt.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)

# ----------------------------------------------------------------------------
# Constraint evaluation helpers
# ----------------------------------------------------------------------------
def check_constraints_relative(tx, ty, tl, tw, rel, pos, cl, cw):
    px, py, pz = pos
    if rel == "right of":
        return px > tx + tl/2 + cl/2
    elif rel == "left of":
        return px < tx - tl/2 - cl/2
    elif rel == "in front of":
        return py < ty - tw/2 - cw/2
    elif rel == "behind":
        return py > ty + tw/2 + cw/2
    elif rel == "side of":
        return (px < tx - tl/2 - cw/2 or
                px > tx + tl/2 + cw/2)
    elif rel == "near":
        return (abs(px - tx) - cl/2 - tl/2 <= NEAR_THRESH and
                abs(py - ty) - cw/2 - tw/2 <= NEAR_THRESH)
    elif rel == "far":
        return (abs(px - tx) - cl/2 - tl/2 > FAR_THRESH or
                abs(py - ty) - cw/2 - tw/2 > FAR_THRESH)

def check_constraints_z_direction(tx, ty, tz, tl, tw, th, h, rel, pos):
    px, py, pz = pos
    if rel == "on":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz == tz + th/2 + h/2 + 0.002)
    elif rel == "above":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz >= tz + th/2 + h/2 + 2)
    
    

def face_ok(rel: str, pS, rS, pT, rT):
    if rel == "face to":
        u = UNIT_VEC[rS]; v = np.array(pT) - np.array(pS)
        if np.allclose(v, 0):
            return False
        v = v / np.linalg.norm(v)
        return float(u @ v) >= math.cos(math.radians(10))
    return True

# ----------------------------------------------------------------------------
# DFS solver with anytime best‑solution tracking
# ----------------------------------------------------------------------------
class SearchTimeout(Exception):
    pass


def solve_layout(scene_json: dict, raw_cons: List[dict], *,
                 radius: float = 2.0, step: float = 0.2,
                 timeout: float = 300.0, max_nodes: int = 200_000, not_placed_itm_idx: int = -1):
    """Return best layout within resource limits (may violate部分约束)."""

    items: Dict[str, Item] = {
        it["id"]: Item(
            id=it["id"], l=it["size"]["x"], w=it["size"]["y"], h=it["size"]["z"],
            init=(it["position"]["x"], it["position"]["y"], it["position"]["z"]),
            rotation=int(round(it["rotation"]["z"])) % 360,
        ) for it in scene_json["items"]
    }
    constraints: List[Constraint] = [Constraint(**c) for c in raw_cons]
    
    
    in_deg = { it: 0 for it in items }
    order_constraint = 1
    for c in constraints:
        if in_deg[c.source] == 0:
            in_deg[c.source] = order_constraint
        order_constraint = order_constraint + 1
    order = sorted(items.keys(), key=lambda k: in_deg[k])
    

    start_time = time.time()
    node_cnt   = 0
    best_sol: Dict[str, Tuple[float,float,float,int]] | None = None
    best_score = -1
    
    # ----------------- helper -----------------
    def generate_positions_init(p0):
        yield p0
        r = step
        while r <= radius:
            xs = np.arange(p0[0]-r, p0[0]+r+EPS, step)
            ys = np.arange(p0[1]-r, p0[1]+r+EPS, step)
            z = p0[2]
            for x in xs:
                for y in ys:
                    if abs(x-p0[0]) < r-EPS and abs(y-p0[1]) < r-EPS:
                        continue
                    yield (round(float(x),3), round(float(y),3), z)
            r += step
            
    def generate_positions_relative(tx, ty, cz, tl, tw, cl, cw, relation, cx, cy):
        if relation == "right of":
            yield(cx, cy, cz)
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS, tx + tl + cl/2 + BUFFER_DIS * 30, step):
                yield (round(float(x),3), round(float(cy),3), cz)
                for y in np.arange(cy, cy + BUFFER_DIS * 100, step):
                    yield (round(float(x),3), round(float(y),3), cz)
                for y in np.arange(cy, cy - BUFFER_DIS * 100, -step):
                    yield (round(float(x),3), round(float(y),3), cz)
                
        elif relation == "left of":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS, tx - tl - cl/2 - BUFFER_DIS * 30, -step):
                yield (round(float(x),3), round(float(cy),3), cz)
                for y in np.arange(cy, cy + BUFFER_DIS * 100, step):
                    yield (round(float(x),3), round(float(y),3), cz)
                for y in np.arange(cy, cy - BUFFER_DIS * 100, -step):
                    yield (round(float(x),3), round(float(y),3), cz)
                
        elif relation == "in front of":
            yield(cx, cy, cz)
            for y in np.arange(ty - tw/2 - cw/2 - BUFFER_DIS, ty - tw - cw/2 - BUFFER_DIS * 30, -step):
                yield (round(float(cx),3), round(float(y),3), cz)
                for x in np.arange(cx, cx + BUFFER_DIS * 100, step):
                    yield (round(float(x),3), round(float(y),3), cz)
                for x in np.arange(cx, cx - BUFFER_DIS * 100, -step):
                    yield (round(float(x),3), round(float(y),3), cz)

        elif relation == "behind":
            yield(cx, cy, cz)
            for y in np.arange(ty + tw/2 + cw/2 + BUFFER_DIS, ty + tw + cw/2 + BUFFER_DIS * 30, step):
                yield (round(float(cx),3), round(float(y),3), cz)
                for x in np.arange(cx, cx + BUFFER_DIS * 100, step):
                    yield (round(float(x),3), round(float(y),3), cz)
                for x in np.arange(cx, cx - BUFFER_DIS * 100, -step):
                    yield (round(float(x),3), round(float(y),3), cz)

        elif relation == "side of":
            yield(cx, ty, cz)
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS, tx - tl - cl/2 - BUFFER_DIS * 30, -step):
                yield (round(float(x),3), round(float(ty),3), cz)
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS, tx + tl + cl/2 + BUFFER_DIS * 30, step):
                yield (round(float(x),3), round(float(ty),3), cz)
                
        elif relation == "near":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - NEAR_THRESH, tx + tl/2 + cl/2 + NEAR_THRESH + EPS, step):
                for y in np.arange(ty - tw/2 - cw/2 - NEAR_THRESH, ty + tw/2 + cw/2 + NEAR_THRESH + EPS, step):
                    yield (round(float(x),3), round(float(y),3), cz)
                    
        elif relation == "far":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - FAR_THRESH, tx + tl/2 + cl/2 + FAR_THRESH + EPS, step):
                for y in np.arange(ty - tw/2 - cw/2 - FAR_THRESH, ty + tw/2 + cw/2 + FAR_THRESH + EPS, step):
                    if math.hypot(x-tx, y-ty) > FAR_THRESH:
                        yield (round(float(x),3), round(float(y),3), cz)
                        
                        
    def generate_positions_z_direction(tx, ty, tz, tl, tw, th, h, relation):
        if relation == "on":
            z = tz + th/2 + h/2 + 0.002
            yield (tx, ty, z)
            for x in np.arange(tx - tl/4, tx + tl/4, step):
                for y in np.arange(ty - tw/4, ty + tw/4, step):
                    yield (round(float(x),3), round(float(y),3), z)
                    
        elif relation == "above":
            for z in np.arange(tz + th/2 + h/2 + 2, tz + th/2 + h/2 + 8, step):
                yield (tx, ty, z)
                for x in np.arange(tx - tl/4, tx + tl/4, step):
                    for y in np.arange(ty - tw/4, ty + tw/4, step):
                        yield (round(float(x),3), round(float(y),3), z)
                        
    not_placed_itm = ""
    def dfs_pos(idx, placed):
        nonlocal not_placed_itm_idx, not_placed_itm
        if idx > not_placed_itm_idx:
            not_placed_itm_idx = idx
            not_placed_itm = order[idx] if idx < len(order) else "all placed"
            
        
        nonlocal node_cnt, best_sol, best_score
        # resource check
        if (time.time()-start_time) > timeout or node_cnt>max_nodes:
            print("time out")
            raise SearchTimeout
        
        if idx == len(order):
            sol_tmp = {**placed}
            sc = idx
            if sc > best_score:
                best_sol, best_score = sol_tmp, sc
                raise FirstSolutionFound()
            return
        cur = order[idx]; item = items[cur]
        item.init = (item.init[0], item.init[1], item.h / 2)  # z init is half height for initial placement
        rel_local = [c for c in constraints if (
            c.source==cur and c.target in placed)]
        

        if len(rel_local) == 0:
            for pos in generate_positions_init(item.init):
                
                node_cnt += 1
                if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                    continue
                placed[cur]=(pos[0], pos[1], pos[2], 0)
                dfs_pos(idx+1, placed)
                placed.pop(cur)
                
        elif len(rel_local) == 1:
            if rel_local[0].relation in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                tx, ty = placed[rel_local[0].target][:2]
                cx, cy, cz = item.init[:3]
                tl, tw = items[rel_local[0].target].l, items[rel_local[0].target].w
                cl, cw = item.l, item.w
                for pos in generate_positions_relative(tx, ty, cz, tl, tw, cl, cw, rel_local[0].relation, cx, cy):
                    
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    if check_constraints_relative(tx, ty, tl, tw, rel_local[0].relation, pos, cl, cw) is False:
                        continue
                    placed[cur] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx+1, placed)
                    placed.pop(cur)
                    
            elif rel_local[0].relation in ("face to"):
                for pos in generate_positions_init(item.init):
                    
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    for rot in ROT_CANDS:
                        if not face_ok(rel_local[0].relation, pos[:2], rot, placed[rel_local[0].target][:2], placed[rel_local[0].target][3]):
                            continue
                        if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, rot, placed[o][3]) for o in placed):
                            continue
                        
                        placed[cur] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx+1, placed)
                        placed.pop(cur)
                        
            elif rel_local[0].relation in ("on", "above"):
                tx, ty, tz = placed[rel_local[0].target][:3]
                tl, tw, th = items[rel_local[0].target].l, items[rel_local[0].target].w, items[rel_local[0].target].h
                for pos in generate_positions_z_direction(tx, ty, tz, tl, tw, th, item.h, rel_local[0].relation):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    if check_constraints_z_direction(tx, ty, tz, tl, tw, th, item.h, rel_local[0].relation, pos) is False:
                        continue
                    placed[cur] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx+1, placed)
                    placed.pop(cur)
                    
        elif len(rel_local) > 1:
            rel_local_sorted = sorted(rel_local, key=lambda c: relation_priority.get(c.relation, float('inf')))
            if rel_local_sorted[0].relation in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                tx, ty = placed[rel_local_sorted[0].target][:2]
                cx, cy, cz = item.init[:3]
                tl, tw = items[rel_local_sorted[0].target].l, items[rel_local_sorted[0].target].w
                cl, cw = item.l, item.w
                
                for pos in generate_positions_relative(tx, ty, cz, tl, tw, cl, cw, rel_local_sorted[0].relation, cx, cy):

                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    if check_constraints_relative(tx, ty, tl, tw, rel_local_sorted[0].relation, pos, cl, cw) is False:
                        continue
                    
                    satisfy = True
                    for i, c in enumerate(rel_local_sorted[1:]):
                        tx_new, ty_new = placed[c.target][:2]
                        tl_new, tw_new = items[c.target].l, items[c.target].w
                        if c.relation in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if check_constraints_relative(tx_new, ty_new, tl_new, tw_new, c.relation, pos, cl, cw) is False:
                                satisfy = False
                                break
                        elif c.relation in ("face to"):
                            for rot in ROT_CANDS:
                                for c_new in rel_local_sorted[i+1:]:
                                    if not face_ok(c_new.relation, pos[:2], rot, placed[c_new.target][:2], placed[c_new.target][3]):
                                        satisfy = False
                                        break
                                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, rot, placed[o][3]) for o in placed):
                                        satisfy = False
                                        break
                                if rot == ROT_CANDS[-1] and not satisfy:
                                    continue
                                if not satisfy:
                                    satisfy = True
                                    continue
                                
                                
                                placed[cur] = (pos[0], pos[1], pos[2], rot)
                                dfs_pos(idx+1, placed)
                                placed.pop(cur)
                                
                            if not satisfy:
                                break
                    if not satisfy:
                        continue
                    
                    placed[cur] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx+1, placed)
                    placed.pop(cur)
                    
            elif rel_local_sorted[0].relation in ("face to"):
                for pos in generate_positions_init(item.init):
                    
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    for rot in ROT_CANDS:
                        if not face_ok(rel_local_sorted[0].relation, pos[:2], rot, placed[rel_local_sorted[0].target][:2], placed[rel_local_sorted[0].target][3]):
                            continue
                        if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, rot, placed[o][3]) for o in placed):
                            continue
                        satisfy = True
                        for c in rel_local_sorted[1:]:
                            if not face_ok(c.relation, pos[:2], rot, placed[c.target][:2], placed[c.target][3]):
                                satisfy = False
                                break
                            if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, rot, placed[o][3]) for o in placed):
                                satisfy = False
                                break
                        if not satisfy:
                            continue
                        placed[cur] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx+1, placed)
                        placed.pop(cur)
                        
            elif rel_local_sorted[0].relation in ("on", "above"):
                tx, ty, tz = placed[rel_local_sorted[0].target][:3]
                tl, tw, th = items[rel_local_sorted[0].target].l, items[rel_local_sorted[0].target].w, items[rel_local_sorted[0].target].h
                cl, cw = item.l, item.w
                for pos in generate_positions_z_direction(tx, ty, tz, tl, tw, th, item.h, rel_local_sorted[0].relation):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, 0, placed[o][3]) for o in placed):
                        continue
                    if check_constraints_z_direction(tx, ty, tz, tl, tw, th, item.h, rel_local_sorted[0].relation, pos) is False:
                        continue
                    
                    satisfy = True
                    for i, c in enumerate(rel_local_sorted[1:]):
                        tx_new, ty_new, tz_new = placed[c.target][:3]
                        tl_new, tw_new, th_new = items[c.target].l, items[c.target].w, items[c.target].h
                        if c.relation in ("on", "above"):
                            if check_constraints_z_direction(tx_new, ty_new, tz_new, tl_new, tw_new, th_new, item.h, c.relation, pos) is False:
                                satisfy = False
                                break
                        elif c.relation in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if check_constraints_relative(tx_new, ty_new, tl_new, tw_new, c.relation, pos, cl, cw) is False:
                                satisfy = False
                                break
                        elif c.relation in ("face to"):
                            for rot in ROT_CANDS:
                                for c_new in rel_local_sorted[i+1:]:
                                    if not face_ok(c_new.relation, pos[:2], rot, placed[c_new.target][:2], placed[c_new.target][3]):
                                        satisfy = False
                                        break
                                    if any(bbox_overlap_with_rotation(pos, placed[o][:3], item.l, item.w, item.h, items[o].l, items[o].w, items[o].h, rot, placed[o][3]) for o in placed):
                                        satisfy = False
                                        break
                                if rot == ROT_CANDS[-1] and not satisfy:
                                    continue
                                if not satisfy:
                                    satisfy = True
                                    continue
                                placed[cur] = (pos[0], pos[1], pos[2], rot)
                                dfs_pos(idx+1, placed)
                                placed.pop(cur)
                    if not satisfy:
                        continue
                    placed[cur] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx+1, placed)
                    placed.pop(cur)
                            
    try:
        dfs_pos(0, {})
    except SearchTimeout:
        print("Timeout reached, stopping search")
    except FirstSolutionFound:
        print("First solution found, stopping search")

    if best_sol is None:
        best_sol = {it.id:(*it.init,it.rotation) for it in items.values()}
    return best_sol, best_score, not_placed_itm

# ----------------------------------------------------------------------------
# Batch driver
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Batch DFS with timeout & best-effort")
    p.add_argument("--scenes_dir", required=True)
    p.add_argument("--constraints_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--timeout_secs", type=float, default=30.0)
    p.add_argument("--max_nodes", type=int, default=20000_000)
    p.add_argument("--radius", type=float, default=20.0)
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--start_idx", type=int, default=1)
    p.add_argument("--end_idx", type=int, default=1)
    args = p.parse_args()

    scenes_dir = Path(args.scenes_dir); cons_dir = Path(args.constraints_dir)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    
    scene_fps = []
    for i in range(args.start_idx, args.end_idx + 1):
        sid = str(i).zfill(4)  
        fp = scenes_dir / f"scene_{sid}" / "scene.json"
        if fp.exists():
            scene_fps.append(str(fp))
        else:
            print(f"[{sid}] scene.json not found, skipping")
    if not scene_fps:
        raise FileNotFoundError(
            f"No scene.json found in {scenes_dir} for indices "
            f"{args.start_idx}-{args.end_idx}"
        )
        

    for idx,scene_fp in enumerate(scene_fps,1):
        p = Path(scene_fp)
        sid = p.parent.name.replace("scene_", "")

        cons_fp = cons_dir / f"constraint_{sid}.json"
        if not cons_fp.exists():
            print(f"[{idx}] {sid}  MISSING constraint → skip")
            continue
        with open(scene_fp) as f: scene_json = json.load(f)
        with open(cons_fp) as f: cons_json  = json.load(f)
        print(f"[{idx}] {sid}  solving…", end=" ")
        sol,score, not_placed_itm = solve_layout(scene_json, cons_json,
                                 radius=args.radius, step=args.step,
                                 timeout=args.timeout_secs, max_nodes=args.max_nodes)
        print(f"not placed item: {not_placed_itm}")

        scene_new = json.loads(json.dumps(scene_json))
        for obj in scene_new["items"]:
            x,y,z,r = sol[obj["id"]]; obj["position"]["x"]=x; obj["position"]["y"]=y; obj["position"]["z"]=z; obj["rotation"]["z"]=r; obj["rotation"]["x"]=0; obj["rotation"]["y"]=0
        json_out = out_dir/f"scene_dfs_result_{sid}.json"
        png_out  = out_dir/f"scene_layout_{sid}.png"
        with open(json_out,"w") as f: json.dump(scene_new,f,indent=2)
        visualize_scene(scene_new,png_out,arrow_scale=1.0)
        print(f"done ✔︎ (score={score})")

    print("\nBatch finished →", out_dir)

if __name__ == "__main__":
    main()

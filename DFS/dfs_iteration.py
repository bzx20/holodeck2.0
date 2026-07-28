from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# ----------------------------------------------------------------------------
# Global constants and geometric utilities
# ----------------------------------------------------------------------------
EPS = 1e-2                # Small epsilon for numeric stability
BUFFER_DIS_Z = 0.01       # Vertical clearance margin for 'on'/'above'
BUFFER_DIS = 0.1          # Horizontal clearance margin
NEAR_THRESH = 2.0         # Threshold for 'near' relation
FAR_THRESH = 8.0          # Threshold for 'far' relation
ALIGN_EPS = 0.5           # Tolerance for alignment checks

# Rotation candidates (in degrees) for orientation sampling
ROT_CANDS = (
    0, 90, 180, 270,
    10, 20, 30, 40, 50, 60,
    120, 150, 210, 240, 300, 330
)

# Precompute unit direction vectors for each candidate angle
UNIT_VEC = {
    θ: np.array([math.sin(math.radians(θ)), -math.cos(math.radians(θ))])
    for θ in ROT_CANDS
}

# Separation thresholds for overlap checks
CLEARANCE = 0.001                   # Minimal separation to avoid collision
CLEARANCE_FOR_OVERLAP = 0.01       # Clearance used in bounding-box overlap test

# Priority order for evaluating multiple constraints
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
    """Raised when a complete valid layout is found early."""
    pass

class SearchTimeout(Exception):
    """Raised when the search exceeds time or node limits."""
    pass

@dataclass
class Item:
    """Represents a scene object with size, initial position, and rotation."""
    id: str
    l: float
    w: float
    h: float
    init: Tuple[float, float, float]
    rotation: int

@dataclass
class Constraint:
    """Defines a spatial constraint between two objects."""
    type: str
    relation: str
    source: str
    target: str

# ----------------------------------------------------------------------------
# Overlap and bounding-box checks
# ----------------------------------------------------------------------------
def _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance):
    """
    Check overlap of two rotated 2D rectangles using the Separating Axis Theorem.
    """
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    d = (p2[:2] - p1[:2]).astype(float)

    th1 = math.radians(r1_deg)
    e1 = np.array([math.cos(th1), math.sin(th1)])
    e2 = np.array([-math.sin(th1), math.cos(th1)])
    th2 = math.radians(r2_deg)
    f1 = np.array([math.cos(th2), math.sin(th2)])
    f2 = np.array([-math.sin(th2), math.cos(th2)])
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

def bbox_overlap_with_rotation(
    p1, p2,
    l1, w1, h1,
    l2, w2, h2,
    r1_deg, r2_deg,
    clearance: float = CLEARANCE_FOR_OVERLAP
) -> bool:
    """
    Check 3D bounding-box overlap: vertical separation then 2D overlap.
    """
    if abs(p1[2] - p2[2]) > (h1 + h2) / 2.0:
        return False
    return _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance)

# ----------------------------------------------------------------------------
# Scene visualization utility
# ----------------------------------------------------------------------------
def visualize_scene(scene: dict, out_png: Path, arrow_scale: float = 0.5):
    """
    Render a top-down view of the scene with rectangles and orientation arrows.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect("equal")
    ax.grid(True, ls="--", lw=0.4)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    base_vec = np.array([0.0, -1.0])
    rot2d = lambda v, t: v @ [[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]

    for it in scene["items"]:
        x, y = it["position"]["x"], it["position"]["y"]
        w0, h0 = it["size"]["x"], it["size"]["y"]
        rot = int(round(it["rotation"]["z"])) % 360
        w_plot, h_plot = (w0, h0) if rot % 180 == 0 else (h0, w0)
        rect = Rectangle((x - w_plot/2, y - h_plot/2), w_plot, h_plot,
                         edgecolor="black", facecolor="none")
        ax.add_patch(rect)
        ax.text(x, y, it["id"], ha="center", va="center", fontsize=8)

        direction = rot2d(base_vec, math.radians(rot)) * arrow_scale
        ax.arrow(x, y, direction[0], direction[1],
                 head_width=arrow_scale*0.1,
                 head_length=arrow_scale*0.2,
                 fc="orange", ec="orange")

    ax.set_title("Layout (top-down)")
    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

# ----------------------------------------------------------------------------
# Constraint evaluation helpers
# ----------------------------------------------------------------------------
def check_constraints_relative(tx, ty, tl, tw, rel, pos, cl, cw):
    """
    Test planar relations between a source at pos and target at (tx,ty).
    """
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
        return px < tx - tl/2 - cw/2 or px > tx + tl/2 + cw/2
    elif rel == "near":
        return (abs(px - tx) - cl/2 - tl/2 <= NEAR_THRESH and
                abs(py - ty) - cw/2 - tw/2 <= NEAR_THRESH)
    elif rel == "far":
        return (abs(px - tx) - cl/2 - tl/2 > FAR_THRESH or
                abs(py - ty) - cw/2 - tw/2 > FAR_THRESH)
    else:
        return False

def check_constraints_z_direction(tx, ty, tz, tl, tw, th, h, rel, pos):
    """
    Test vertical relations 'on' and 'above' for a source at pos.
    """
    px, py, pz = pos
    if rel == "on":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz == tz + th/2 + h/2 + 0.002)
    elif rel == "above":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz >= tz + th/2 + h/2 + 2)
    else:
        return False

def face_ok(rel: str, pS, rS, pT, rT):
    """
    Check 'face to' orientation: the source must face the target.
    """
    if rel == "face to":
        u = UNIT_VEC[rS]
        v = np.array(pT) - np.array(pS)
        if np.allclose(v, 0):
            return False
        v = v / np.linalg.norm(v)
        return float(u @ v) >= math.cos(math.radians(10))
    return True

# ----------------------------------------------------------------------------
# DFS solver with anytime best-solution tracking
# ----------------------------------------------------------------------------
def solve_layout(scene_json: dict, raw_cons: List[dict], *,
                 radius: float = 2.0, step: float = 0.2,
                 timeout: float = 300.0, max_nodes: int = 200_000,
                 not_placed_itm_idx: int = -1):
    """
    Solve object placement under spatial constraints via DFS.
    Returns the best solution, its score, and the first unplaced item.
    """
    # Initialize items
    items: Dict[str, Item] = {
        it["id"]: Item(
            id=it["id"],
            l=it["size"]["x"],
            w=it["size"]["y"],
            h=it["size"]["z"],
            init=(it["position"]["x"], it["position"]["y"], it["position"]["z"]),
            rotation=int(round(it["rotation"]["z"])) % 360,
        )
        for it in scene_json["items"]
    }
    # Parse constraints
    constraints: List[Constraint] = [Constraint(**c) for c in raw_cons]

    # Determine placement order by constraint dependencies
    in_deg = {it_id: 0 for it_id in items}
    order_constraint = 1
    for c in constraints:
        if in_deg[c.source] == 0:
            in_deg[c.source] = order_constraint
        order_constraint += 1
    order = sorted(items.keys(), key=lambda k: in_deg[k])

    start_time = time.time()
    node_cnt = 0
    best_sol: Dict[str, Tuple[float, float, float, int]] | None = None
    best_score = -1
    not_placed_itm = ""

    # Position sampling helpers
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
        # Yield positions satisfying a given planar relation to a target
        if relation == "right of":
            yield(cx, cy, cz)
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS,
                               tx + tl + cl/2 + BUFFER_DIS * 30, step):
                yield (round(float(x),3), round(float(cy),3), cz)
        elif relation == "left of":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS,
                               tx - tl - cl/2 - BUFFER_DIS * 30, -step):
                yield (round(float(x),3), round(float(cy),3), cz)
        elif relation == "in front of":
            yield(cx, cy, cz)
            for y in np.arange(ty - tw/2 - cw/2 - BUFFER_DIS,
                               ty - tw - cw/2 - BUFFER_DIS * 30, -step):
                yield (round(float(cx),3), round(float(y),3), cz)
        elif relation == "behind":
            yield(cx, cy, cz)
            for y in np.arange(ty + tw/2 + cw/2 + BUFFER_DIS,
                               ty + tw + cw/2 + BUFFER_DIS * 30, step):
                yield (round(float(cx),3), round(float(y),3), cz)
        elif relation == "side of":
            yield(cx, ty, cz)
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS,
                               tx - tl - cl/2 - BUFFER_DIS * 30, -step):
                yield (round(float(x),3), round(float(ty),3), cz)
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS,
                               tx + tl + cl/2 + BUFFER_DIS * 30, step):
                yield (round(float(x),3), round(float(ty),3), cz)
        elif relation == "near":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - NEAR_THRESH,
                               tx + tl/2 + cl/2 + NEAR_THRESH + EPS, step):
                for y in np.arange(ty - tw/2 - cw/2 - NEAR_THRESH,
                                   ty + tw/2 + cw/2 + NEAR_THRESH + EPS, step):
                    yield (round(float(x),3), round(float(y),3), cz)
        elif relation == "far":
            yield(cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - FAR_THRESH,
                               tx + tl/2 + cl/2 + FAR_THRESH + EPS, step):
                for y in np.arange(ty - tw/2 - cw/2 - FAR_THRESH,
                                   ty + tw/2 + cw/2 + FAR_THRESH + EPS, step):
                    if math.hypot(x-tx, y-ty) > FAR_THRESH:
                        yield (round(float(x),3), round(float(y),3), cz)

    def generate_positions_z_direction(tx, ty, tz, tl, tw, th, h, relation):
        # Yield positions satisfying a vertical relation to a target
        if relation == "on":
            z = tz + th/2 + h/2 + 0.002
            yield (tx, ty, z)
            for x in np.arange(tx - tl/4, tx + tl/4 + EPS, step):
                for y in np.arange(ty - tw/4, ty + tw/4 + EPS, step):
                    yield (round(float(x),3), round(float(y),3), z)
        elif relation == "above":
            for z in np.arange(tz + th/2 + h/2 + 2,
                               tz + th/2 + h/2 + 8 + EPS, step):
                yield (tx, ty, z)
                for x in np.arange(tx - tl/4, tx + tl/4 + EPS, step):
                    for y in np.arange(ty - tw/4, ty + tw/4 + EPS, step):
                        yield (round(float(x),3), round(float(y),3), z)

    # Recursive DFS function
    def dfs_pos(idx, placed):
        nonlocal not_placed_itm_idx, not_placed_itm, node_cnt, best_sol, best_score
        if idx > not_placed_itm_idx:
            not_placed_itm_idx = idx
            not_placed_itm = order[idx] if idx < len(order) else "all placed"
        if (time.time() - start_time) > timeout or node_cnt > max_nodes:
            print("Search timed out")
            raise SearchTimeout
        if idx == len(order):
            sol_tmp = placed.copy()
            score_tmp = idx
            if score_tmp > best_score:
                best_sol, best_score = sol_tmp, score_tmp
                raise FirstSolutionFound()
            return

        cur_id = order[idx]
        item = items[cur_id]
        item.init = (item.init[0], item.init[1], item.h / 2)
        rel_local = [c for c in constraints if c.source == cur_id and c.target in placed]

        if not rel_local:
            for pos in generate_positions_init(item.init):
                node_cnt += 1
                if any(bbox_overlap_with_rotation(
                        pos, placed[o][:3],
                        item.l, item.w, item.h,
                        items[o].l, items[o].w, items[o].h,
                        0, placed[o][3]
                    ) for o in placed):
                    continue
                placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                dfs_pos(idx + 1, placed)
                placed.pop(cur_id)

        elif len(rel_local) == 1:
            c = rel_local[0]
            rel = c.relation
            tx, ty, tz = placed[c.target][:3]
            tl, tw, th = items[c.target].l, items[c.target].w, items[c.target].h
            cl, cw = item.l, item.w

            if rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                for pos in generate_positions_relative(
                        tx, ty, item.init[2],
                        tl, tw, cl, cw,
                        rel, item.init[0], item.init[1]):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    if not check_constraints_relative(tx, ty, tl, tw, rel, pos, cl, cw):
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

            elif rel == "face to":
                for pos in generate_positions_init(item.init):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    for rot in ROT_CANDS:
                        if not face_ok(rel, pos[:2], rot,
                                       placed[c.target][:2], placed[c.target][3]):
                            continue
                        if any(bbox_overlap_with_rotation(
                                pos, placed[o][:3],
                                item.l, item.w, item.h,
                                items[o].l, items[o].w, items[o].h,
                                rot, placed[o][3]
                            ) for o in placed):
                            continue
                        placed[cur_id] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx + 1, placed)
                        placed.pop(cur_id)

            elif rel in ("on", "above"):
                for pos in generate_positions_z_direction(tx, ty, tz, tl, tw, th, item.h, rel):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    if not check_constraints_z_direction(tx, ty, tz, tl, tw, th, item.h, rel, pos):
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

        else:
            rel_local_sorted = sorted(rel_local, key=lambda c: relation_priority.get(c.relation, float('inf')))
            primary = rel_local_sorted[0]
            rel = primary.relation
            tx, ty, tz = placed[primary.target][:3]
            tl, tw, th = items[primary.target].l, items[primary.target].w, items[primary.target].h
            cl, cw = item.l, item.w

            if rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                for pos in generate_positions_relative(
                        tx, ty, item.init[2],
                        tl, tw, cl, cw,
                        rel, item.init[0], item.init[1]):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    if not check_constraints_relative(tx, ty, tl, tw, rel, pos, cl, cw):
                        continue
                    satisfy = True
                    for c2 in rel_local_sorted[1:]:
                        sub_rel = c2.relation
                        tx2, ty2, tz2 = placed[c2.target][:3]
                        tl2, tw2, th2 = items[c2.target].l, items[c2.target].w, items[c2.target].h
                        if sub_rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if not check_constraints_relative(tx2, ty2, tl2, tw2, sub_rel, pos, cl, cw):
                                satisfy = False
                                break
                        elif sub_rel == "face to":
                            if not any(face_ok(sub_rel, pos[:2], rot,
                                               placed[c2.target][:2], placed[c2.target][3]) for rot in ROT_CANDS):
                                satisfy = False
                                break
                        elif sub_rel in ("on", "above"):
                            if not any(check_constraints_z_direction(tx2, ty2, tz2, tl2, tw2, th2, item.h, sub_rel, p)
                                       for p in generate_positions_z_direction(tx2, ty2, tz2, tl2, tw2, th2, item.h, sub_rel)):
                                satisfy = False
                                break
                    if not satisfy:
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

            elif rel == "face to":
                for pos in generate_positions_init(item.init):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    for rot in ROT_CANDS:
                        if not face_ok(rel, pos[:2], rot,
                                       placed[primary.target][:2], placed[primary.target][3]):
                            continue
                        satisfy = True
                        for c2 in rel_local_sorted[1:]:
                            sub_rel = c2.relation
                            if sub_rel == "face to":
                                if not face_ok(sub_rel, pos[:2], rot,
                                               placed[c2.target][:2], placed[c2.target][3]):
                                    satisfy = False
                                    break
                            else:
                                pass
                        if not satisfy:
                            continue
                        placed[cur_id] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx + 1, placed)
                        placed.pop(cur_id)

            elif rel in ("on", "above"):
                for pos in generate_positions_z_direction(tx, ty, tz, tl, tw, th, item.h, rel):
                    node_cnt += 1
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    if not check_constraints_z_direction(tx, ty, tz, tl, tw, th, item.h, rel, pos):
                        continue
                    satisfy = True
                    for c2 in rel_local_sorted[1:]:
                        sub_rel = c2.relation
                        tx2, ty2, tz2 = placed[c2.target][:3]
                        tl2, tw2, th2 = items[c2.target].l, items[c2.target].w, items[c2.target].h
                        if sub_rel in ("on", "above"):
                            if not check_constraints_z_direction(tx2, ty2, tz2, tl2, tw2, th2, item.h, sub_rel, pos):
                                satisfy = False
                                break
                        elif sub_rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if not check_constraints_relative(tx2, ty2, tl2, tw2, sub_rel, pos, cl, cw):
                                satisfy = False
                                break
                        elif sub_rel == "face to":
                            if not any(face_ok(sub_rel, pos[:2], rot,
                                               placed[c2.target][:2], placed[c2.target][3]) for rot in ROT_CANDS):
                                satisfy = False
                                break
                    if not satisfy:
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

    try:
        dfs_pos(0, {})
    except SearchTimeout:
        print("Search timed out, terminating search")
    except FirstSolutionFound:
        print("First complete solution found, exiting early")

    if best_sol is None:
        best_sol = {it.id: (*it.init, it.rotation) for it in items.values()}
    return best_sol, best_score, not_placed_itm

# ----------------------------------------------------------------------------
# Main single-scene entry point
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Solve layout for a single scene using DFS")
    parser.add_argument("--scenes_dir", required=True,
                        help="Directory containing scene_X folders with scene.json")
    parser.add_argument("--constraints_dir", required=True,
                        help="Directory containing constraint_XXXX.json files")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to save result JSON and PNG")
    parser.add_argument("--timeout_secs", type=float, default=300.0,
                        help="Maximum time (seconds) for DFS search")
    parser.add_argument("--max_nodes", type=int, default=200_000,
                        help="Maximum number of DFS nodes to explore")
    parser.add_argument("--radius", type=float, default=20.0,
                        help="Initial search radius (meters)")
    parser.add_argument("--step", type=float, default=0.2,
                        help="Grid step size for sampling (meters)")
    parser.add_argument("--scene_idx", type=int, default=1,
                        help="Scene index (1-based) to process")

    args = parser.parse_args()

    scenes_dir = Path(args.scenes_dir)
    cons_dir = Path(args.constraints_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sid = f"{args.scene_idx:04d}"
    scene_fp = scenes_dir / f"scene_{sid}" / "scene.json"
    if not scene_fp.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_fp}")
    cons_fp = cons_dir / f"constraint_{sid}.json"
    if not cons_fp.exists():
        raise FileNotFoundError(f"Constraint file not found: {cons_fp}")

    with open(scene_fp, "r", encoding="utf-8") as f:
        scene_json = json.load(f)
    with open(cons_fp, "r", encoding="utf-8") as f:
        cons_json = json.load(f)

    print(f"Solving layout for scene {sid}...", end=" ")
    sol, score, not_placed = solve_layout(
        scene_json, cons_json,
        radius=args.radius,
        step=args.step,
        timeout=args.timeout_secs,
        max_nodes=args.max_nodes
    )
    print(f"First unplaced item: {not_placed}")

    if not_placed != "all placed":
        instr_dir = out_dir / "edit_instructions"
        instr_dir.mkdir(parents=True, exist_ok=True)
        instr_fp = instr_dir / f"edit_instructions_{sid}.txt"
        with open(instr_fp, "w", encoding="utf-8") as f:
            f.write(not_placed)
        sys.exit(1)

    scene_new = json.loads(json.dumps(scene_json))
    for obj in scene_new["items"]:
        x, y, z, r = sol[obj["id"]]
        obj["position"]["x"] = x
        obj["position"]["y"] = y
        obj["position"]["z"] = z
        obj["rotation"]["z"] = r
        obj["rotation"]["x"] = 0
        obj["rotation"]["y"] = 0

    json_out = out_dir / f"scene_dfs_result_{sid}.json"
    png_out = out_dir / f"scene_layout_{sid}.png"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(scene_new, f, indent=2)
    visualize_scene(scene_new, png_out, arrow_scale=1.0)
    print(f"Done ✔ (score={score})")
    sys.exit(0)

if __name__ == "__main__":
    main()

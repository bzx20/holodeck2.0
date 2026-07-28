#!/usr/bin/env python3
"""
Batch DFS layout solver for 3D scenes under spatial constraints.
"""

from __future__ import annotations

import argparse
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
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ----------------------------------------------------------------------------
# Global constants and geometry helpers
# ----------------------------------------------------------------------------
EPS = 1e-2                # Numerical tolerance
BUFFER_DIS_Z = 0.01       # Vertical clearance for 'on'/'above' checks
BUFFER_DIS = 0.1          # Horizontal clearance margin
NEAR_THRESH = 2.0         # 'near' distance threshold
FAR_THRESH = 8.0          # 'far' distance threshold
ALIGN_EPS = 0.5           # Alignment tolerance

# Candidate rotation angles (degrees) for orientation sampling
ROT_CANDS = (0, 10, 20, 30, 40, 50, 60,
             90, 120, 150, 180, 210, 240, 270, 300, 330)

# Precompute unit vectors for each rotation
UNIT_VEC = {
    θ: np.array([math.sin(math.radians(θ)), -math.cos(math.radians(θ))])
    for θ in ROT_CANDS
}

# Clearances to avoid overlap
CLEARANCE = 0.001
CLEARANCE_FOR_OVERLAP = 0.01

# Priority ordering for multiple constraint types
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
    """Signal that a complete layout has been found early."""
    pass

class SearchTimeout(Exception):
    """Signal that the search exceeded time or node limits."""
    pass

@dataclass
class Item:
    """Representation of a scene object."""
    id: str
    l: float
    w: float
    h: float
    init: Tuple[float, float, float]
    rotation: int

@dataclass
class Constraint:
    """Definition of a spatial constraint."""
    type: str
    relation: str
    source: str
    target: str

# ----------------------------------------------------------------------------
# Overlap checking functions
# ----------------------------------------------------------------------------
def _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance):
    """
    Check overlap of two rotated rectangles in 2D using the Separating Axis Theorem.
    """
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    d = p2[:2] - p1[:2]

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
        proj_dist = abs(np.dot(d, axis))
        rA = a1 * abs(np.dot(e1, axis)) + b1 * abs(np.dot(e2, axis))
        rB = a2 * abs(np.dot(f1, axis)) + b2 * abs(np.dot(f2, axis))
        if proj_dist > (rA + rB + clearance):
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
    Check 3D bounding-box overlap: first along Z, then in XY plane.
    """
    # Vertical separation check
    if abs(p1[2] - p2[2]) > (h1 + h2) / 2.0:
        return False
    # 2D overlap check
    return _rects_overlap_2d(p1, p2, l1, w1, l2, w2, r1_deg, r2_deg, clearance)

# ----------------------------------------------------------------------------
# Scene visualization
# ----------------------------------------------------------------------------
def visualize_scene(scene: dict, out_png: Path, arrow_scale: float = 0.5):
    """
    Draw a top-down layout: rectangles for objects plus orientation arrows.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_aspect("equal")
    ax.grid(True, ls="--", lw=0.4)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    base_vector = np.array([0.0, -1.0])
    rot2d = lambda v, θ: v @ [[math.cos(θ), math.sin(θ)],
                              [-math.sin(θ), math.cos(θ)]]

    for it in scene["items"]:
        x = it["position"]["x"]
        y = it["position"]["y"]
        w0 = it["size"]["x"]
        h0 = it["size"]["y"]
        rot = int(round(it["rotation"]["z"])) % 360
        # Swap width/height if rotated by 90° or 270°
        w_plot, h_plot = (w0, h0) if rot % 180 == 0 else (h0, w0)

        rect = Rectangle((x - w_plot/2, y - h_plot/2),
                         w_plot, h_plot,
                         edgecolor="black", facecolor="none")
        ax.add_patch(rect)
        ax.text(x, y, it["id"], ha="center", va="center", fontsize=8)

        direction = rot2d(base_vector, math.radians(rot)) * arrow_scale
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
    Test 2D spatial relations: right of, left of, in front of, behind, side of, near, far.
    """
    px, py, _ = pos
    if rel == "right of":
        return px > tx + tl/2 + cl/2 and abs(py - ty) <= tw/4
    if rel == "left of":
        return px < tx - tl/2 - cl/2 and abs(py - ty) <= tw/4
    if rel == "in front of":
        return py < ty - tw/2 - cw/2 and abs(px - tx) <= tl/4
    if rel == "behind":
        return py > ty + tw/2 + cw/2 and abs(px - tx) <= tl/4
    if rel == "side of":
        return px < tx - tl/2 - cw/2 or px > tx + tl/2 + cw/2
    if rel == "near":
        return (abs(px - tx) - cl/2 - tl/2 <= NEAR_THRESH and
                abs(py - ty) - cw/2 - tw/2 <= NEAR_THRESH)
    if rel == "far":
        return (abs(px - tx) - cl/2 - tl/2 > FAR_THRESH or
                abs(py - ty) - cw/2 - tw/2 > FAR_THRESH)
    return False

def check_constraints_z_direction(tx, ty, tz, tl, tw, th, h, rel, pos):
    """
    Test vertical relations: 'on' (resting) and 'above' (suspended).
    """
    px, py, pz = pos
    if rel == "on":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz == tz + th/2 + h/2 + 0.002)
    if rel == "above":
        return (abs(px - tx) <= tl/2 - BUFFER_DIS_Z and
                abs(py - ty) <= tw/2 - BUFFER_DIS_Z and
                pz >= tz + th/2 + h/2 + 2)
    return False

def face_ok(rel: str, pS, rS, pT, rT):
    """
    Check 'face to' orientation: source facing target within 10° tolerance.
    """
    if rel != "face to":
        return True
    u = UNIT_VEC[rS]
    v = np.array(pT) - np.array(pS)
    if np.allclose(v, 0):
        return False
    v = v / np.linalg.norm(v)
    return float(u @ v) >= math.cos(math.radians(10))

# ----------------------------------------------------------------------------
# DFS solver with anytime best-solution tracking
# ----------------------------------------------------------------------------
def solve_layout(
    scene_json: dict,
    raw_cons: List[dict],
    *,
    radius: float = 2.0,
    step: float = 0.1,
    timeout: float = 300.0,
    max_nodes: int = 200_000,
    not_placed_itm_idx: int = -1
):
    """
    Attempt to place all items to satisfy spatial constraints using DFS.
    Returns: (best_solution, best_score, first_unplaced_item).
    """
    # Initialize item objects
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

    # Determine ordering based on constraint dependencies
    in_deg = {item_id: 0 for item_id in items}
    order_sequence = 1
    for c in constraints:
        if in_deg[c.source] == 0:
            in_deg[c.source] = order_sequence
        order_sequence += 1
    order = sorted(items.keys(), key=lambda k: in_deg[k])

    start_time = time.time()
    node_cnt = 0
    best_sol: Dict[str, Tuple[float, float, float, int]] | None = None
    best_score = -1
    not_placed_itm = ""

    # Position sampling helpers
    def generate_positions_init(p0):
        """Yield positions in expanding square rings around p0."""
        yield p0
        r = step
        while r <= radius:
            xs = np.arange(p0[0] - r, p0[0] + r + EPS, step)
            ys = np.arange(p0[1] - r, p0[1] + r + EPS, step)
            z = p0[2]
            for x in xs:
                for y in ys:
                    if abs(x - p0[0]) < r - EPS and abs(y - p0[1]) < r - EPS:
                        continue
                    yield (round(float(x), 3), round(float(y), 3), z)
            r += step

    def generate_positions_relative(tx, ty, cz, tl, tw, cl, cw, relation, cx, cy):
        """
        Yield candidate positions for planar relations (right/left/in front/behind).
        """
        if relation == "right of":
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS,
                               tx + tl + cl/2 + BUFFER_DIS*30,
                               step):
                yield (round(float(x), 3), cy, cz)
        elif relation == "left of":
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS,
                               tx - tl - cl/2 - BUFFER_DIS*30,
                               -step):
                yield (round(float(x), 3), cy, cz)
        elif relation == "in front of":
            for y in np.arange(ty - tw/2 - cw/2 - BUFFER_DIS,
                               ty - tw - cw/2 - BUFFER_DIS*30,
                               -step):
                yield (cx, round(float(y), 3), cz)
        elif relation == "behind":
            for y in np.arange(ty + tw/2 + cw/2 + BUFFER_DIS,
                               ty + tw + cw/2 + BUFFER_DIS*30,
                               step):
                yield (cx, round(float(y), 3), cz)
        elif relation == "side of":
            yield (cx, ty, cz)
            for x in np.arange(tx - tl/2 - cl/2 - BUFFER_DIS,
                               tx - tl - cl/2 - BUFFER_DIS*30,
                               -step):
                yield (round(float(x), 3), ty, cz)
            for x in np.arange(tx + tl/2 + cl/2 + BUFFER_DIS,
                               tx + tl + cl/2 + BUFFER_DIS*30,
                               step):
                yield (round(float(x), 3), ty, cz)
        elif relation == "near":
            yield (cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - NEAR_THRESH,
                               tx + tl/2 + cl/2 + NEAR_THRESH + EPS,
                               step):
                for y in np.arange(ty - tw/2 - cw/2 - NEAR_THRESH,
                                   ty + tw/2 + cw/2 + NEAR_THRESH + EPS,
                                   step):
                    yield (round(float(x), 3), round(float(y), 3), cz)
        elif relation == "far":
            yield (cx, cy, cz)
            for x in np.arange(tx - tl/2 - cl/2 - FAR_THRESH,
                               tx + tl/2 + cl/2 + FAR_THRESH + EPS,
                               step):
                for y in np.arange(ty - tw/2 - cw/2 - FAR_THRESH,
                                   ty + tw/2 + cw/2 + FAR_THRESH + EPS,
                                   step):
                    if math.hypot(x - tx, y - ty) > FAR_THRESH:
                        yield (round(float(x), 3), round(float(y), 3), cz)

    def generate_positions_z_direction(tx, ty, tz, tl, tw, th, h, relation):
        """Yield candidate positions for vertical relations ('on' or 'above')."""
        if relation == "on":
            z = tz + th/2 + h/2 + 0.002
            yield (tx, ty, z)
            for x in np.arange(tx - tl/4, tx + tl/4 + EPS, step):
                for y in np.arange(ty - tw/4, ty + tw/4 + EPS, step):
                    yield (round(float(x), 3), round(float(y), 3), z)
        elif relation == "above":
            for z in np.arange(tz + th/2 + h/2 + 2,
                               tz + th/2 + h/2 + 8 + EPS,
                               step):
                yield (tx, ty, z)
                for x in np.arange(tx - tl/4, tx + tl/4 + EPS, step):
                    for y in np.arange(ty - tw/4, ty + tw/4 + EPS, step):
                        yield (round(float(x), 3), round(float(y), 3), z)

    def dfs_pos(idx, placed):
        nonlocal not_placed_itm_idx, not_placed_itm, node_cnt, best_sol, best_score
        # Track first unplaced item index
        if idx > not_placed_itm_idx:
            not_placed_itm_idx = idx
            not_placed_itm = order[idx] if idx < len(order) else "all placed"
        # Timeout or node limit check
        if (time.time() - start_time) > timeout or node_cnt > max_nodes:
            print("Search timed out, stopping search")
            raise SearchTimeout
        # If all items placed, record solution
        if idx == len(order):
            current_score = idx
            if current_score > best_score:
                best_sol, best_score = placed.copy(), current_score
                raise FirstSolutionFound()
            return

        cur_id = order[idx]
        item = items[cur_id]
        # Set initial Z to half height
        item.init = (item.init[0], item.init[1], item.h / 2)
        # Collect constraints where this item is the source and the target is already placed
        local_cons = [c for c in constraints if c.source == cur_id and c.target in placed]

        # No constraints: place at initial position
        if not local_cons:
            x, y, z = item.init
            placed[cur_id] = (x, y, z, item.rotation)
            dfs_pos(idx + 1, placed)
            placed.pop(cur_id)

        # Single constraint branch
        elif len(local_cons) == 1:
            c = local_cons[0]
            rel = c.relation
            tx, ty, tz = placed[c.target][:3]
            tl, tw, th = items[c.target].l, items[c.target].w, items[c.target].h
            cl, cw = item.l, item.w

            # Planar relations
            if rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                for pos in generate_positions_relative(
                        tx, ty, item.init[2], tl, tw, cl, cw,
                        rel, item.init[0], item.init[1]):
                    node_cnt += 1
                    # Overlap check
                    if any(bbox_overlap_with_rotation(
                            pos, placed[o][:3],
                            item.l, item.w, item.h,
                            items[o].l, items[o].w, items[o].h,
                            0, placed[o][3]
                        ) for o in placed):
                        continue
                    # Constraint check
                    if not check_constraints_relative(tx, ty, tl, tw, rel, pos, cl, cw):
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

            # Orientation relation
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
                        placed[cur_id] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx + 1, placed)
                        placed.pop(cur_id)

            # Vertical relations
            elif rel in ("on", "above"):
                for pos in generate_positions_z_direction(
                        tx, ty, tz, tl, tw, th, item.h, rel):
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

        # Multiple constraints branch
        else:
            sorted_cons = sorted(local_cons, key=lambda c: relation_priority.get(c.relation, float('inf')))
            primary = sorted_cons[0]
            rel = primary.relation
            tx, ty, tz = placed[primary.target][:3]
            tl, tw, th = items[primary.target].l, items[primary.target].w, items[primary.target].h
            cl, cw = item.l, item.w

            # Handle primary planar constraint
            if rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                for pos in generate_positions_relative(
                        tx, ty, item.init[2], tl, tw, cl, cw,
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
                    # Check remaining constraints
                    satisfy = True
                    for c2 in sorted_cons[1:]:
                        sub_rel = c2.relation
                        tx2, ty2, tz2 = placed[c2.target][:3]
                        tl2, tw2, th2 = items[c2.target].l, items[c2.target].w, items[c2.target].h
                        if sub_rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if not check_constraints_relative(tx2, ty2, tl2, tw2, sub_rel, pos, cl, cw):
                                satisfy = False
                                break
                        elif sub_rel == "face to":
                            if not any(face_ok(sub_rel, pos[:2], rot,
                                              placed[c2.target][:2], placed[c2.target][3])
                                       for rot in ROT_CANDS):
                                satisfy = False
                                break
                        elif sub_rel in ("on", "above"):
                            if not any(check_constraints_z_direction(
                                    tx2, ty2, tz2, tl2, tw2, th2, item.h, sub_rel, p)
                                       for p in generate_positions_z_direction(
                                           tx2, ty2, tz2, tl2, tw2, th2, item.h, sub_rel)):
                                satisfy = False
                                break
                    if not satisfy:
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

            # Orientation primary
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
                        for c2 in sorted_cons[1:]:
                            if c2.relation == "face to":
                                if not face_ok("face to", pos[:2], rot,
                                               placed[c2.target][:2], placed[c2.target][3]):
                                    satisfy = False
                                    break
                        if not satisfy:
                            continue
                        placed[cur_id] = (pos[0], pos[1], pos[2], rot)
                        dfs_pos(idx + 1, placed)
                        placed.pop(cur_id)

            # Vertical primary
            elif rel in ("on", "above"):
                for pos in generate_positions_z_direction(
                        tx, ty, tz, tl, tw, th, item.h, rel):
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
                    for c2 in sorted_cons[1:]:
                        sub_rel = c2.relation
                        tx2, ty2, tz2 = placed[c2.target][:3]
                        tl2, tw2, th2 = items[c2.target].l, items[c2.target].w, items[c2.target].h
                        if sub_rel in ("on", "above"):
                            if not check_constraints_z_direction(
                                    tx2, ty2, tz2, tl2, tw2, th2,
                                    item.h, sub_rel, pos):
                                satisfy = False
                                break
                        elif sub_rel in ("right of", "left of", "in front of", "behind", "side of", "near", "far"):
                            if not check_constraints_relative(
                                    tx2, ty2, tl2, tw2, sub_rel, pos, cl, cw):
                                satisfy = False
                                break
                        elif sub_rel == "face to":
                            if not any(face_ok("face to", pos[:2], rot,
                                              placed[c2.target][:2], placed[c2.target][3])
                                   for rot in ROT_CANDS):
                                satisfy = False
                                break
                    if not satisfy:
                        continue
                    placed[cur_id] = (pos[0], pos[1], pos[2], 0)
                    dfs_pos(idx + 1, placed)
                    placed.pop(cur_id)

    # Start DFS search
    try:
        dfs_pos(0, {})
    except SearchTimeout:
        print("Search timed out, terminating early")
    except FirstSolutionFound:
        print("First complete solution found, exiting early")

    # Fallback to initial positions if no solution found
    if best_sol is None:
        best_sol = {it.id: (*it.init, it.rotation) for it in items.values()}

    return best_sol, best_score, not_placed_itm

# ----------------------------------------------------------------------------
# Main single-scene entry point
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Solve layout for one scene using DFS under constraints."
    )
    parser.add_argument(
        "--scene_json",
        required=True,
        help="Path to the input scene JSON file"
    )
    parser.add_argument(
        "--constraint_json",
        required=True,
        help="Path to the input constraint JSON file"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to save the output JSON and PNG"
    )
    parser.add_argument(
        "--timeout_secs",
        type=float,
        default=30.0,
        help="Maximum time (seconds) allowed for DFS search"
    )
    parser.add_argument(
        "--max_nodes",
        type=int,
        default=200_000,
        help="Maximum number of DFS nodes to explore"
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=20.0,
        help="Initial search radius (in scene units)"
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.1,
        help="Grid step size for sampling candidate positions"
    )

    args = parser.parse_args()

    scene_path = Path(args.scene_json)
    cons_path = Path(args.constraint_json)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with scene_path.open("r", encoding="utf-8") as f:
        scene_data = json.load(f)
    with cons_path.open("r", encoding="utf-8") as f:
        cons_data = json.load(f)

    print("Starting layout solver...", end=" ")
    solution, score, first_unplaced = solve_layout(
        scene_data,
        cons_data,
        radius=args.radius,
        step=args.step,
        timeout=args.timeout_secs,
        max_nodes=args.max_nodes
    )
    print(f"done (score={score}), first unplaced: {first_unplaced}")

    # Apply solution to the scene structure
    scene_out = json.loads(json.dumps(scene_data))
    for obj in scene_out["items"]:
        x, y, z, r = solution[obj["id"]]
        obj["position"]["x"] = x
        obj["position"]["y"] = y
        obj["position"]["z"] = z
        obj["rotation"]["z"] = r
        obj["rotation"]["x"] = 0
        obj["rotation"]["y"] = 0

    json_out = out_dir / "scene_dfs_result.json"
    png_out = out_dir / "scene_layout.png"

    with json_out.open("w", encoding="utf-8") as f:
        json.dump(scene_out, f, indent=2)
    visualize_scene(scene_out, png_out, arrow_scale=1.0)

    print("Output written to:", out_dir)
    sys.exit(0)

if __name__ == "__main__":
    main()

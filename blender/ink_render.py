"""Render a Mixamo animation as an ink drawing whose marks follow form, with a simulated cloak.

Run with Blender (headless), not the project venv:
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P blender/ink_render.py -- \
        --fbx ~/applied_project/mixamo/"Old Man Walk.fbx" --out /tmp/ink_test --frames 33

Per frame, everything is recomputed from geometry + light (nothing is a texture glued to a surface):
  - dark masses: diffuse lighting -> toon threshold with a screen-space noisy edge (new noise every 2 frames)
  - pen lines: Freestyle silhouettes / contours / creases / suggestive contours with rough, varying thickness
  - cloak: cloth simulation pinned at the shoulders, body and joints as colliders, so folds form and move
Output: <out>/frames/00000.png ... (RGBA, transparent background; composite onto paper afterwards) at 16 fps
timing (source is 30 fps), plus <out>/params.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector

SRC_FPS = 30.0
OUT_FPS = 16.0


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--fbx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=33, help="output frames at 16 fps (4n+1)")
    ap.add_argument("--start", type=float, default=0.0, help="start offset into the motion, seconds")
    ap.add_argument("--start-frac", type=float, default=None,
                    help="0-1: start as a fraction of the usable range (overrides --start): the whole cycle for a "
                         "loop, [0, duration - clip length] for a one-shot motion")
    ap.add_argument("--loop", default="auto", choices=["auto", "1", "0"],
                    help="auto = loop if the motion ends where it starts (walk cycles), else play it once")
    ap.add_argument("--start-mode", default="active", choices=["active", "uniform"],
                    help="active: --start-frac picks among windows where the pose changes most (long motions have "
                         "pauses); uniform: anywhere in the usable range")
    ap.add_argument("--max-hold", type=float, default=0.25,
                    help="one-shots shorter than (clip - this) s are slowed down to fill the clip (max 2.5x) instead "
                         "of padding still frames")
    ap.add_argument("--coded", default="none",
                    choices=["none", "elbow", "arm_raise", "bend", "head_turn", "body_turn", "weight_shift"],
                    help="add a coded joint motion on top of the FBX (use a standing idle as --fbx)")
    ap.add_argument("--coded-side", default="L", choices=["L", "R", "B"], help="his left / right / both (arms)")
    ap.add_argument("--coded-mode", default="forward", choices=["forward", "side", "flex", "extend"],
                    help="arm_raise: forward / side; elbow: flex (bend further) / extend (straighten)")
    ap.add_argument("--coded-amp", type=float, default=80.0, help="deg at full extent")
    ap.add_argument("--coded-delay", type=float, default=0.2, help="s into the clip before it starts")
    ap.add_argument("--coded-rise", type=float, default=0.9, help="s to reach full extent (eased)")
    ap.add_argument("--coded-hold", type=float, default=0.2, help="s held at full extent before returning")
    ap.add_argument("--coded-pattern", default="go", choices=["go", "return"], help="return = go back afterwards")
    ap.add_argument("--floor", type=int, default=1, help="invisible floor the cloak can pool on (kneel/sit)")
    ap.add_argument("--stick", default="none", choices=["none", "auto", "L", "R"],
                    help="a walking staff in his hand (auto = the hand held higher during the motion, e.g. the "
                         "gripping hand in 'Iv Pole Walking'); rigid in the hand, from above the grip to the floor")
    ap.add_argument("--ridges", type=int, default=0, help="also draw Freestyle ridges & valleys (fold lines)")
    ap.add_argument("--preroll", type=int, default=45, help="source frames simulated before the clip")
    ap.add_argument("--cam-az", type=float, default=40.0,
                    help="camera azimuth, deg: 0 = facing the figure, 90 = pure side view; 3/4 views ~30-55")
    ap.add_argument("--cam-el", type=float, default=6.0, help="camera elevation, deg")
    ap.add_argument("--light-rel", type=float, default=-55.0, help="key light azimuth relative to the camera, deg "
                    "(0 = from the camera; +-40..80 = angled key light)")
    ap.add_argument("--light-el", type=float, default=42.0)
    ap.add_argument("--threshold", type=float, default=0.2, help="tone below this = solid black mass (deepest shadow)")
    ap.add_argument("--hatch-band", type=float, default=0.65, help="tones in [threshold, threshold+band] get hatched "
                    "(the shadow plateau sits at ~0.2-0.35, lit surfaces above ~1.0)")
    ap.add_argument("--hatch-spacing", type=float, default=18.0, help="px between hatch strokes")
    ap.add_argument("--hatch-follow", type=float, default=0.55,
                    help="0 = all hatching on one diagonal, 1 = hatch direction fully from the surface orientation")
    ap.add_argument("--hatch-scale", type=float, default=0.5,
                    help="multiplies hatch stroke width (0 = no hatching, only solid masses + pen lines)")
    ap.add_argument("--hatch-step", type=float, default=30.0,
                    help="hatch directions snap to multiples of this angle (deg): coherent patches of parallel strokes")
    ap.add_argument("--edge-noise", type=float, default=0.18, help="roughness of mass edges")
    ap.add_argument("--line", type=float, default=2.0, help="pen line base thickness, px")
    ap.add_argument("--rough", type=float, default=0.0,
                    help="0-1 inconsistency within a drawing: wavier/uneven/broken hatching, jagged overshooting "
                         "outlines with more pressure variation, rougher mass edges")
    ap.add_argument("--boil", type=float, default=0.0,
                    help="0-1 how much hatching and outlines are redrawn between held drawings (on twos); "
                         "a partial change scaled by this, not a full re-randomisation")
    ap.add_argument("--min-stroke", type=float, default=14.0, help="drop pen strokes shorter than this, px")
    ap.add_argument("--cloak", type=int, default=1)
    ap.add_argument("--hood", type=int, default=1)
    ap.add_argument("--head", default="cavity", choices=["cavity", "face", "bare"],
                    help="cavity: head shrunk inside the hood (dark opening; for faceless mannequins); face: hood "
                         "with the character's real head in the opening; bare: no hood")
    ap.add_argument("--beard", type=int, default=0)
    ap.add_argument("--beard-len", type=float, default=0.28, help="m")
    ap.add_argument("--beard-clumps", type=int, default=16)
    ap.add_argument("--hair", type=int, default=0, help="long locks spilling out of the hood at the temples")
    ap.add_argument("--hair-len", type=float, default=0.4, help="m")
    ap.add_argument("--framing", default="full", choices=["full", "half", "bust"],
                    help="full figure / waist-up / head-and-shoulders (closer framings make beard + hood detail big)")
    ap.add_argument("--cloak-len", type=float, default=1.15, help="m below the shoulders")
    ap.add_argument("--cloak-open", type=float, default=0.0,
                    help="front opening of the cloak below the chest, deg of its circumference (0 = closed); "
                         "arms come out through it when they reach, point or straighten")
    ap.add_argument("--fill", type=float, default=0.86, help="figure height as a fraction of frame height")
    ap.add_argument("--res", default="480x832")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug-tone", type=int, default=0, help="render the raw lighting tone (for tuning thresholds)")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- scene setup

def import_fbx(path: str):
    """Import a Mixamo FBX. Bone names are normalized to "mixamorig:*" (other characters use "mixamorig12:" etc.;
    renaming updates the animation curves and the meshes' vertex groups). Hair-card meshes (eyelashes, hair: flat
    strips that only look like hair through a transparency texture, which this renderer ignores) are removed."""
    import re
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for b in arm.data.bones:
        b.name = re.sub(r"^mixamorig\d+:", "mixamorig:", b.name)
    for o in [o for o in bpy.data.objects if o.type == "MESH" and re.search(r"eyelash|hair|brow", o.name, re.I)]:
        print("removed hair-card mesh", o.name)
        bpy.data.objects.remove(o, do_unlink=True)
    bodies = [o for o in bpy.data.objects if o.type == "MESH"]
    return arm, bodies


def _fcurves(act):
    # Blender 4.4+ slotted actions keep curves in layers/strips/channelbags; older ones in act.fcurves.
    try:
        return [fc for layer in act.layers for strip in layer.strips for bag in strip.channelbags
                for fc in bag.fcurves]
    except AttributeError:
        return list(act.fcurves)


def is_cycle(fcurves, f0: float, f1: float, tol: float = 0.08) -> bool:
    """A motion loops if every bone rotation ends where it started (walk cycles do; sit down / turn 180 don't)."""
    rots = [fc for fc in fcurves if "rotation" in fc.data_path]
    return bool(rots) and max(abs(fc.evaluate(f1) - fc.evaluate(f0)) for fc in rots) < tol


def prepare_action(arm, loop: str, preroll: int, min_dur: float = 0.0) -> tuple[float, float, bool, float]:
    """Remove forward drift from the hips (the figure moves in place), then either
    - loop:     cycle every curve forever (the clip can start anywhere in the cycle), or
    - one-shot: slow it down if it is shorter than `min_dur` s (max 2.5x; a slower real motion, not padded stills),
                then shift it `preroll` frames later, so the first pose holds while the cloth settles and
                the clip (which starts at f0 + preroll + start) never runs past a seam.
    Returns (f0, f1, looping, stretch); f1 includes the stretch, the preroll shift is NOT included."""
    act = arm.animation_data.action
    f0, f1 = act.frame_range
    fcurves = _fcurves(act)
    looping = is_cycle(fcurves, f0, f1) if loop == "auto" else loop in ("1", "yes", "true")
    dur = (f1 - f0) / SRC_FPS
    stretch = 1.0 if looping or dur >= min_dur else min(min_dur / dur, 2.5)
    # Which hips location channel is vertical in the world (Mixamo bones are rotated vs. the world)?
    hb = arm.pose.bones["mixamorig:Hips"].bone
    rot = arm.matrix_world.to_3x3() @ hb.matrix_local.to_3x3()
    vertical = max(range(3), key=lambda i: abs(rot.col[i].normalized().z))
    print(f"hips: vertical location channel = {vertical}")
    for fc in fcurves:
        if not looping and fc.data_path.endswith('"mixamorig:Hips"].location') and fc.array_index != vertical:
            # One-shots (walk then turn, step back, ...): travel isn't a straight line, so remove a smoothed
            # trend (+-0.5 s moving average) of each horizontal channel; steps' small sway stays, height stays.
            ks = list(fc.keyframe_points)
            ys = np.array([kp.co.y for kp in ks])
            if len(ks) > 3 and ys.max() - ys.min() > 5.0:
                w = 15
                trend = np.convolve(np.pad(ys, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
                for kp, d in zip(ks, trend - trend[0], strict=True):
                    kp.co.y -= d
                    kp.handle_left.y -= d
                    kp.handle_right.y -= d
        elif fc.data_path.endswith('"mixamorig:Hips"].location') and fc.array_index != vertical:
            v0, v1 = fc.evaluate(f0), fc.evaluate(f1)
            if abs(v1 - v0) > 5.0:  # armature units are cm (scale 0.01): >5 cm drift = locomotion axis
                for kp in fc.keyframe_points:
                    d = (v1 - v0) * (kp.co.x - f0) / (f1 - f0)
                    kp.co.y -= d
                    kp.handle_left.y -= d
                    kp.handle_right.y -= d
        if looping:
            fc.modifiers.new("CYCLES")
        else:  # constant extrapolation (the default) holds the first/last pose outside the shifted range
            for kp in fc.keyframe_points:
                for pt in (kp.co, kp.handle_left, kp.handle_right):
                    pt.x = f0 + (pt.x - f0) * stretch + preroll
        fc.update()
    if stretch != 1.0:
        print(f"one-shot {dur:.2f}s slowed down {stretch:.2f}x to {dur * stretch:.2f}s")
    return f0, f0 + (f1 - f0) * stretch, looping, stretch


def motion_energy(arm, a: float, b: float) -> np.ndarray:
    """Pose change per source frame over [a, b] (sum of |change| of every bone rotation channel); e[i] = a+i -> a+i+1.
    Evaluates the final curves (after drift removal / stretch / shift; CYCLES wrap for loops)."""
    fcs = [fc for fc in _fcurves(arm.animation_data.action) if "rotation" in fc.data_path]
    frames = np.arange(int(math.floor(a)), int(math.ceil(b)) + 2)
    vals = np.array([[fc.evaluate(float(f)) for fc in fcs] for f in frames])
    return np.abs(np.diff(vals, axis=0)).sum(axis=1)


# Coded motions: (bone, axis, gain x amplitude). Axis is a WORLD axis or HINGE (the elbow's own hinge, from the
# current upper-arm and forearm directions; +angle = more flexion). The figure faces -Y; his left is +X; up is +Z.
# Signs (checked with a pose-only test): about +X a hanging arm swings back for +angle (forward = -) and the torso
# tips forward for +angle; about +Z, +angle turns him to his left; about +Y, +angle leans him to his left.
# Old Man Idle (the base) holds the hands clasped in front with the elbows bent ~110 deg.
_X, _Y, _Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
HINGE = "hinge"


def coded_spec(args) -> list[tuple[str, Vector, float]]:
    a = math.radians(args.coded_amp)
    sides = {"L": ["Left"], "R": ["Right"], "B": ["Left", "Right"]}[args.coded_side]
    turn = 1.0 if args.coded_side != "R" else -1.0          # head/body turn + weight shift: L (or B) = his left
    m = "mixamorig:"
    spec: list[tuple[str, Vector, float]] = []
    if args.coded == "elbow":                                # flex: bend further; extend: straighten the arm down
        sgn = 1.0 if args.coded_mode == "flex" else -1.0
        for s in sides:
            spec += [(m + s + "Arm", _X, -0.15 * a * sgn), (m + s + "ForeArm", HINGE, a * sgn)]
    elif args.coded == "arm_raise":                          # raise the upper arm, straighten the elbow to reach
        for s in sides:
            if args.coded_mode == "side":                    # abduction: his left arm rises towards +X
                spec.append((m + s + "Arm", _Y, -a if s == "Left" else a))
            else:
                spec.append((m + s + "Arm", _X, -a))
            spec.append((m + s + "ForeArm", HINGE, -0.5 * a))
    elif args.coded == "bend":
        spec = [(m + "Spine", _X, a / 3), (m + "Spine1", _X, a / 3), (m + "Spine2", _X, a / 3), (m + "Neck", _X, 0.15 * a)]
    elif args.coded == "head_turn":
        spec = [(m + "Neck", _Z, 0.4 * a * turn), (m + "Head", _Z, 0.6 * a * turn)]
    elif args.coded == "body_turn":
        spec = [(m + "Hips", _Z, a * turn), (m + "Head", _Z, 0.15 * a * turn)]
    elif args.coded == "weight_shift":                       # lean the hips one way, counter with chest and head
        spec = [(m + "Hips", _Y, a * turn), (m + "Spine1", _Y, -0.6 * a * turn), (m + "Head", _Y, -0.3 * a * turn)]
    return spec


def coded_envelope(t: float, args) -> float:
    """0 -> 1 eased (smoothstep) after a delay; 'return' eases back to 0 after a hold. t = s since clip start."""
    def ease(x: float) -> float:
        x = min(max(x, 0.0), 1.0)
        return x * x * (3 - 2 * x)
    w = ease((t - args.coded_delay) / args.coded_rise)
    if args.coded_pattern == "return":
        w *= 1.0 - ease((t - args.coded_delay - args.coded_rise - args.coded_hold) / args.coded_rise)
    return w


def apply_coded(arm, args, clip_start: float) -> None:
    """Layer the coded motion onto the (shifted, one-shot) base action by rewriting each bone's quaternion keys.
    Each bone turns about a WORLD axis through its joint at angle gain*envelope(t); ancestors' added rotations are
    accounted for, so a bent spine and a turned head compose correctly."""
    spec = coded_spec(args)
    pbs = arm.pose.bones
    spec.sort(key=lambda s: len(pbs[s[0]].parent_recursive))   # parents first
    inv = arm.matrix_world.to_3x3().normalized().inverted()     # world axis -> armature space
    keys: dict[str, list[dict[int, object]]] = {}
    for fc in _fcurves(arm.animation_data.action):
        for name, _, _ in spec:
            if fc.data_path == f'pose.bones["{name}"].rotation_quaternion':
                keys.setdefault(name, [None] * 4)[fc.array_index] = {int(round(kp.co.x)): kp for kp in fc.keyframe_points}
    for name, _, _ in spec:
        if name not in keys or any(k is None for k in keys[name]) or pbs[name].rotation_mode != "QUATERNION":
            raise SystemExit(f"coded motion: {name} has no baked quaternion keys in this FBX")
    frames = sorted(f for f in keys[spec[0][0]][0] if f >= clip_start - 1)
    sc = bpy.context.scene
    base = {}
    hinge = {}
    for f in frames:                                          # armature-space bone orientations of the base motion
        sc.frame_set(f)
        base[f] = {n: pbs[n].matrix.to_3x3().normalized().to_quaternion() for n, _, _ in spec}
        for n, ax, _ in spec:
            if isinstance(ax, str):                           # elbow hinge = upper x fore (world), +angle = flex
                up = bone_world(arm, n) - bone_world(arm, n.replace("ForeArm", "Arm"))
                fo = bone_world(arm, n.replace("ForeArm", "Hand")) - bone_world(arm, n)
                hinge[(f, n)] = up.cross(fo).normalized()
    for f in frames:
        w = coded_envelope((f - clip_start) / SRC_FPS, args)
        if w == 0.0:
            continue
        applied: list[tuple[str, Quaternion]] = []
        for name, axis, gain in spec:
            anc = {p.name for p in pbs[name].parent_recursive}
            C = Quaternion()
            for n2, R2 in applied:                            # hierarchy order: deeper ancestors apply last
                if n2 in anc:
                    C = R2 @ C
            if isinstance(axis, str):                         # the hinge turns with the (modified) upper arm
                A = C @ (inv @ hinge[(f, name)]).normalized()
            else:
                A = (inv @ axis).normalized()
            R = Quaternion(A, gain * w)
            M = C @ base[f][name]
            kps = [keys[name][i][f] for i in range(4)]
            q = Quaternion([kp.co.y for kp in kps])
            q2 = q @ (M.inverted() @ R @ M)
            if q2.dot(q) < 0:
                q2.negate()
            for kp, v in zip(kps, q2, strict=True):
                d = v - kp.co.y
                kp.co.y += d
                kp.handle_left.y += d
                kp.handle_right.y += d
            applied.append((name, R))
    for fc in _fcurves(arm.animation_data.action):
        fc.update()
    print(f"coded: {args.coded} side={args.coded_side} mode={args.coded_mode} amp={args.coded_amp} "
          f"delay={args.coded_delay} rise={args.coded_rise} hold={args.coded_hold} pattern={args.coded_pattern}")


def bone_world(arm, name: str) -> Vector:
    pb = arm.pose.bones[name]
    return arm.matrix_world @ pb.head


def _torso_points(bodies) -> np.ndarray:
    """World xyz of the body/clothing vertices at the current frame, without arms and hands (their dominant vertex
    group is an arm/hand bone): what the cloak must fit around."""
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in bodies:
        names = {g.index: g.name for g in o.vertex_groups}
        ev = o.evaluated_get(dg)
        mw = ev.matrix_world
        same = len(ev.data.vertices) == len(o.data.vertices)
        for i, ve in enumerate(ev.data.vertices):
            if same and o.data.vertices[i].groups:
                g = max(o.data.vertices[i].groups, key=lambda g: g.weight)
                n = names.get(g.group, "")
                if "Arm" in n or "Hand" in n:
                    continue
            p = mw @ ve.co
            pts.append((p.x, p.y, p.z))
    return np.array(pts)


def make_cloak(arm, length: float, open_deg: float = 0.0, ground: float | None = None, bodies=None):
    """Cloak: a yoke from a pinned neck ring over the shoulders, then a long drape; follows the chest bone."""
    sc = bpy.context.scene
    sc.frame_set(int(sc.frame_start))
    neck = bone_world(arm, "mixamorig:Neck")
    cx, cy = neck.x, neck.y
    if ground is not None:
        # Keep the hem >= 22 cm above the floor (mid-shin). A hem at or under the floor starts the cloth inside the
        # floor collider, or drags it along the floor under the feet; either throws the cloak off (Dec 4 pilot:
        # 1.4 m on the shorter, hunched Ch01 reached 4 cm below the floor).
        max_len = (neck.z - 0.04) - (ground + 0.22)
        if length > max_len:
            print(f"cloak: length {length:.2f} m -> {max_len:.2f} m (hem 22 cm above the floor)")
            length = max_len
    # A yoke closes the top: from a small ring around the neck the cloth slopes out over the shoulders, then falls.
    # (An open tube with its rim at shoulder height showed as a hard line across the shoulders.) The body part starts
    # wide enough to clear the arms; a narrow drape caught the swinging forearms and bunched up at the chest.
    yoke, rings, segs = 7, 34, 56
    profile = []
    for r in range(yoke):
        t = r / (yoke - 1)
        profile.append((neck.z + 0.06 - 0.10 * t, 0.09 + 0.18 * t ** 0.7, 0.08 + 0.10 * t ** 0.7))
    for r in range(1, rings):
        t = r / (rings - 1)
        profile.append((neck.z - 0.04 - t * length, 0.27 + 0.13 * t ** 0.8, 0.18 + 0.16 * t ** 0.8))
    if bodies:
        # Fit the character: every ring (except the pinned neck ring) clears the torso/clothes at its height by >= 3 cm,
        # and the drape never narrows going down. The default sizes were made for the slim X Bot; on the bulkier
        # Ch01 the shoulder ring started inside the chest and the cloth was pushed in through the body (Dec 4 pilot).
        P = _torso_points(bodies)
        grown = 1.0
        for i in range(1, len(profile)):
            z, rx, ry = profile[i]
            sl = P[np.abs(P[:, 2] - z) < 0.03]
            if len(sl):
                s = float(np.sqrt(((sl[:, 0] - cx) / rx) ** 2 + ((sl[:, 1] - cy) / ry) ** 2).max())
                if s * 1.0 > 1.0 - 0.03 / min(rx, ry):
                    rx, ry = rx * s + 0.03, ry * s + 0.03
                    grown = max(grown, s)
            if i >= yoke:                                   # the drape never narrows going down
                rx, ry = max(rx, profile[i - 1][1]), max(ry, profile[i - 1][2])
            profile[i] = (z, rx, ry)
        if grown > 1.0:
            print(f"cloak: fitted to the body (rings up to {grown:.2f}x the default size)")
    bm = bmesh.new()
    grid = []
    for z, rx, ry in profile:
        row = []
        for k in range(segs):
            a = 2 * math.pi * k / segs
            row.append(bm.verts.new((cx + rx * math.cos(a), cy + ry * math.sin(a), z)))
        grid.append(row)
    rings = len(grid)
    front = 1.5 * math.pi                                   # the figure faces -Y: a = 270 deg is the front
    for r in range(rings - 1):
        for k in range(segs):
            mid = 2 * math.pi * (k + 0.5) / segs
            off = abs((mid - front + math.pi) % (2 * math.pi) - math.pi)
            if open_deg > 0 and r >= yoke + 1 and off < math.radians(open_deg) / 2:
                continue                                    # front opening from the chest down
            bm.faces.new((grid[r][k], grid[r][(k + 1) % segs], grid[r + 1][(k + 1) % segs], grid[r + 1][k]))
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    me = bpy.data.meshes.new("Cloak")
    bm.to_mesh(me)
    bm.free()
    cloak = bpy.data.objects.new("Cloak", me)
    sc.collection.objects.link(cloak)
    vg = cloak.vertex_groups.new(name="pin")
    vg.add([v.index for v in me.vertices if v.index < segs], 1.0, "REPLACE")   # only the neckline ring is pinned
    # Follow the upper-spine bone. Child Of with its inverse set to the bone's current world matrix keeps the cloak
    # exactly where it was built (this includes the armature's 0.01 scale, which plain bone parenting got wrong).
    pb = arm.pose.bones["mixamorig:Spine2"]
    con = cloak.constraints.new("CHILD_OF")
    con.target = arm
    con.subtarget = "mixamorig:Spine2"
    con.inverse_matrix = (arm.matrix_world @ pb.matrix).inverted()
    mod = cloak.modifiers.new("Cloth", "CLOTH")
    cs = mod.settings
    cs.quality = 10
    cs.mass = 0.7
    cs.tension_stiffness = cs.compression_stiffness = 15
    cs.shear_stiffness = 8
    cs.bending_stiffness = 0.15
    cs.air_damping = 3.0
    cs.vertex_group_mass = "pin"
    cs.pin_stiffness = 6.0       # 2 let a cloak caught by the legs/floor slide off the shoulders
    cc = mod.collision_settings
    cc.distance_min = 0.012
    cc.collision_quality = 5
    cc.use_self_collision = False
    pc = mod.point_cache
    pc.frame_start = int(sc.frame_start)
    pc.frame_end = int(sc.frame_end)
    # Slightly thicker shell so it reads as heavy cloth in the toon shading.
    sol = cloak.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.008
    sub = cloak.modifiers.new("Smooth", "SUBSURF")
    sub.levels = sub.render_levels = 1
    # Render-only, so the viewport depsgraph (which steps the sim) keeps the cloth's own vertices and indices for the
    # QA check in main(); renders still get the thickness and smoothing.
    sol.show_viewport = sub.show_viewport = False
    cloak["qa_verts"] = [(yoke - 2) * segs, (yoke + 2) * segs]   # shoulder rings: never cut by the front opening
    cloak.modifiers.new("Collision", "COLLISION")            # the hood's cowl rests on the cloak
    cloak.collision.thickness_outer = 0.01
    return cloak


def make_hood(arm, face: bool = False):
    """A cowl over the mannequin's featureless head. The head itself is shrunk inside it (bone constraint), so the
    face opening shows the cowl's inside, which the material inks solid black (backfacing): a dark cavity, as in
    drawings of hooded figures. The lower part drops and flares over the cloak's neckline. Follows the head bone
    (rotation/position only)."""
    sc = bpy.context.scene
    sc.frame_set(int(sc.frame_start))
    base, top = bone_world(arm, "mixamorig:Head"), bone_world(arm, "mixamorig:HeadTop_End")
    neck = bone_world(arm, "mixamorig:Neck")
    hl = (top - base).length
    # face: a roomier hood set further back, so the real head fits and the face sits in the opening
    c = base + (top - base) * 0.5 + Vector((0, 0.06 if face else 0.02, 0.0))   # behind the head centre (face is -Y)
    r = hl * (0.8 if face else 0.52)
    drop = (c.z - (neck.z - 0.11))                            # cowl reaches just below the cloak's pinned top
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=72 if face else 44, v_segments=48 if face else 30, radius=r)
    for v in bm.verts:
        v.co.y *= 1.1
        v.co.z *= 1.12
        if v.co.z < 0:
            t = -v.co.z / (r * 1.12)                          # 0 at the equator .. 1 at the bottom
            v.co.z = -t * drop
            k = 1 + (0.31 / r - 1) * t ** 1.6                 # flare to ~0.31 m: a shoulder cape over the cloak's neckline
            v.co.x *= k
            v.co.y *= k
    if face:
        # Peak: pull the front of the crown forward and a little down, so the hood's edge overhangs the forehead and
        # throws the upper face into shadow (as in drawings of hooded figures).
        for v in bm.verts:
            front = max(0.0, -v.co.y / r)                     # 0 at the sides/back .. 1 at the very front
            up = max(0.0, min(1.0, (v.co.z - 0.05 * r) / (0.7 * r)))
            w = front ** 2 * up * (1.0 - up) * 4.0            # strongest halfway up the front of the crown
            v.co.y -= 0.35 * r * w
            v.co.z -= 0.08 * r * w

    def in_opening(p: Vector) -> bool:
        if not face:
            return (p.normalized().dot(Vector((0, -1, 0))) > 0.5 and -0.35 * drop < p.z < 0.75 * r)
        # oval in front view, from the chin up to just under the peak
        zc, az, ax = -0.12 * r, 0.62 * r, 0.52 * r
        return p.y < -0.2 * r and (p.x / ax) ** 2 + ((p.z - zc) / az) ** 2 < 1.0

    cut = [f for f in bm.faces
           if in_opening(f.calc_center_median())                              # face opening
           or f.calc_center_median().z < -0.97 * drop]                     # open bottom
    bmesh.ops.delete(bm, geom=cut, context="FACES")
    me = bpy.data.meshes.new("Hood")
    bm.to_mesh(me)
    bm.free()
    hood = bpy.data.objects.new("Hood", me)
    hood.location = c
    sc.collection.objects.link(hood)
    pb = arm.pose.bones["mixamorig:Head"]
    con = hood.constraints.new("CHILD_OF")
    con.target, con.subtarget = arm, "mixamorig:Head"
    con.use_scale_x = con.use_scale_y = con.use_scale_z = False
    loc, rot, _ = (arm.matrix_world @ pb.matrix).decompose()   # scale-free parent matrix (scale isn't inherited)
    from mathutils import Matrix
    con.inverse_matrix = (Matrix.Translation(loc) @ rot.to_matrix().to_4x4()).inverted()
    if not face:  # shrink the featureless head inside the hood (constraint wins over any keyed scale)
        ls = pb.constraints.new("LIMIT_SCALE")
        ls.owner_space = "LOCAL"
        for ax in "xyz":
            setattr(ls, f"use_max_{ax}", True)
            setattr(ls, f"max_{ax}", 0.45)
    # Cloth: pinned at the crown (smooth falloff), the sides and cowl drape and swing with the head.
    vg = hood.vertex_groups.new(name="pin")
    for v in me.vertices:
        w = min(1.0, max(0.0, (v.co.z + 0.25 * r) / (0.45 * r)))   # crown down to the ears pinned; cowl free
        if w > 0:
            vg.add([v.index], w, "REPLACE")
    collider = bpy.data.objects.new("HeadCollider", bpy.data.meshes.new("HeadCollider"))
    cbm = bmesh.new()
    bmesh.ops.create_uvsphere(cbm, u_segments=24, v_segments=16, radius=r * 0.88)
    cbm.to_mesh(collider.data); cbm.free()
    collider.location = c
    sc.collection.objects.link(collider)
    cc2 = collider.constraints.new("CHILD_OF")
    cc2.target, cc2.subtarget = arm, "mixamorig:Head"
    cc2.use_scale_x = cc2.use_scale_y = cc2.use_scale_z = False
    cc2.inverse_matrix = con.inverse_matrix.copy()
    collider.modifiers.new("Collision", "COLLISION")
    collider.collision.thickness_outer = 0.01
    collider.hide_render = True
    mod = hood.modifiers.new("Cloth", "CLOTH")
    cs = mod.settings
    cs.quality = 10
    cs.mass = 0.3
    cs.tension_stiffness = cs.compression_stiffness = 14
    cs.shear_stiffness = 6
    cs.bending_stiffness = 1.5
    cs.air_damping = 2.0
    cs.vertex_group_mass = "pin"
    cs.pin_stiffness = 3.0
    mod.collision_settings.distance_min = 0.01
    mod.collision_settings.collision_quality = 5
    mod.point_cache.frame_start = int(sc.frame_start)
    mod.point_cache.frame_end = int(sc.frame_end)
    hood.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.012
    hood.modifiers.new("Smooth", "SUBSURF").levels = 1
    hood["top_z"] = c.z + r * 1.12
    return hood


def make_strands(arm, args, kind: str):
    """Beard (clumps hanging from the lower rim of the hood opening) or hair (long locks at the temples): tapered
    cloth ribbons, pinned at the root, simulated with the body/cloak/head as colliders, so they lag, swing and settle
    with the head. Drawn by the ink material (shadow hatching) + Freestyle edges (each ribbon reads as strokes)."""
    import random
    rnd = random.Random(args.seed * 7 + (1 if kind == "beard" else 2))
    sc = bpy.context.scene
    sc.frame_set(int(sc.frame_start))
    base, top = bone_world(arm, "mixamorig:Head"), bone_world(arm, "mixamorig:HeadTop_End")
    hl = (top - base).length
    c = base + (top - base) * 0.5 + Vector((0, 0.02, 0.0))      # same centre as the hood
    r = hl * 0.52
    if kind == "beard":
        n, length = args.beard_clumps, args.beard_len
        phis = [math.radians(-55 + 110 * (i + 0.5) / n + rnd.uniform(-4, 4)) for i in range(n)]
        z0, R, w0 = -0.30 * r, 0.62 * r, 0.026
    else:
        n, length = 8, args.hair_len
        phis = [math.radians(s * rnd.uniform(68, 98)) for s in (-1, 1) for _ in range(n // 2)]
        z0, R, w0 = 0.05 * r, 0.85 * r, 0.03
    segs = 12
    bm = bmesh.new()
    root_weight = {}
    for phi in phis:
        L = length * rnd.uniform(0.7, 1.15)
        w = w0 * rnd.uniform(0.75, 1.3)
        out = Vector((math.sin(phi), -math.cos(phi), 0.0))          # outward from the face (face is -Y)
        tang = Vector((math.cos(phi), math.sin(phi), 0.0))
        anchor = c + out * R + Vector((0, 0, z0))
        lean = out * rnd.uniform(0.15, 0.35) + Vector((rnd.uniform(-0.1, 0.1), 0, -1))
        lean.normalize()
        rows = []
        for j in range(segs + 1):
            t = j / segs
            pos = anchor + lean * (L * t) + out * (0.04 * math.sin(t * math.pi) * rnd.uniform(0.3, 1.0))
            half = 0.5 * w * (1 - 0.85 * t)
            a = bm.verts.new(pos - tang * half)
            b = bm.verts.new(pos + tang * half)
            rows.append((a, b))
            wt = 1.0 if t <= 0.1 else max(0.0, 1 - (t - 0.1) / 0.12)
            if wt > 0:
                root_weight[a] = root_weight[b] = wt
        for j in range(segs):
            bm.faces.new((rows[j][0], rows[j][1], rows[j + 1][1], rows[j + 1][0]))
    bm.verts.index_update()
    pins = {v.index: wgt for v, wgt in root_weight.items()}
    name = "Beard" if kind == "beard" else "Hair"
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    vg = ob.vertex_groups.new(name="pin")
    for i, wgt in pins.items():
        vg.add([i], wgt, "REPLACE")
    pb = arm.pose.bones["mixamorig:Head"]
    con = ob.constraints.new("CHILD_OF")
    con.target, con.subtarget = arm, "mixamorig:Head"
    con.use_scale_x = con.use_scale_y = con.use_scale_z = False
    loc, rot, _ = (arm.matrix_world @ pb.matrix).decompose()
    from mathutils import Matrix
    con.inverse_matrix = (Matrix.Translation(loc) @ rot.to_matrix().to_4x4()).inverted()
    mod = ob.modifiers.new("Cloth", "CLOTH")
    cs = mod.settings
    cs.quality = 10
    cs.mass = 0.06
    cs.tension_stiffness = cs.compression_stiffness = 25
    cs.shear_stiffness = 6
    cs.bending_stiffness = 1.5 if kind == "beard" else 0.8
    cs.air_damping = 1.2
    cs.vertex_group_mass = "pin"
    cs.pin_stiffness = 4.0
    mod.collision_settings.distance_min = 0.006
    mod.collision_settings.collision_quality = 4
    mod.point_cache.frame_start = int(sc.frame_start)
    mod.point_cache.frame_end = int(sc.frame_end)
    ob.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.004
    return ob


def add_colliders(bodies) -> None:
    for o in bodies:
        m = o.modifiers.new("Collision", "COLLISION")
        o.collision.thickness_outer = 0.015
        o.collision.cloth_friction = 5.0
        del m


def feet_z(bodies) -> float:
    """Lowest body vertex at the current frame (the ground)."""
    dg = bpy.context.evaluated_depsgraph_get()
    return min((o.evaluated_get(dg).matrix_world @ v.co).z for o in bodies for v in o.evaluated_get(dg).data.vertices)


def make_stick(arm, side: str, ground: float):
    """A walking staff held in one hand: vertical through the grip at the first frame, then rigid in the hand."""
    sc = bpy.context.scene
    f_a, f_b = int(sc.frame_start), int(sc.frame_end)
    if side == "auto":                                        # the gripping hand is the one held higher
        mean_z = {s: 0.0 for s in ("Left", "Right")}
        for f in range(f_a, f_b + 1, max(1, (f_b - f_a) // 12)):
            sc.frame_set(f)
            for s in mean_z:
                mean_z[s] += bone_world(arm, f"mixamorig:{s}Hand").z
        side = "L" if mean_z["Left"] > mean_z["Right"] else "R"
    s = "Left" if side == "L" else "Right"
    sc.frame_set(f_a)
    grip = (bone_world(arm, f"mixamorig:{s}Hand") + bone_world(arm, f"mixamorig:{s}HandMiddle1")) * 0.5
    top, bottom = grip.z + 0.22, ground
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.016, depth=top - bottom,
                                        location=(grip.x, grip.y, (top + bottom) * 0.5))
    stick = bpy.context.active_object
    stick.name = "Stick"
    pb = arm.pose.bones[f"mixamorig:{s}Hand"]
    con = stick.constraints.new("CHILD_OF")
    con.target, con.subtarget = arm, f"mixamorig:{s}Hand"
    con.use_scale_x = con.use_scale_y = con.use_scale_z = False
    from mathutils import Matrix
    loc, rot, _ = (arm.matrix_world @ pb.matrix).decompose()
    con.inverse_matrix = (Matrix.Translation(loc) @ rot.to_matrix().to_4x4()).inverted()
    stick.modifiers.new("Collision", "COLLISION")            # the cloak drapes around it
    stick.collision.thickness_outer = 0.01
    print(f"stick in his {s.lower()} hand, {top - bottom:.2f} m")
    return stick


def add_floor(bodies) -> None:
    """Invisible ground at the feet (lowest body vertex now) so the cloak pools when he kneels or sits."""
    z = feet_z(bodies)
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, z - 0.005))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.hide_render = True
    floor.modifiers.new("Collision", "COLLISION")
    floor.collision.thickness_outer = 0.01
    floor.collision.cloth_friction = 8.0


def ink_material(args, res: tuple[int, int], backface_ink: bool = True, name: str = "Ink"):
    """Emission material that draws, per pixel and per frame:
      tone t  = diffuse lighting (Shader to RGB), so it is recomputed from the current shape and light
      black   where t + edge noise < threshold                      (solid masses with rough edges)
      hatch   where threshold <= t < threshold + band: parallel strokes, thicker as t gets darker; stroke
              direction = a fixed diagonal blended with the surface orientation in screen space, so the
              hatching turns as the form turns (it is not a texture stuck on the surface)
      white   otherwise
    All noise is in screen space and mass edges re-seeded every 2 output frames (on twos); hatch noise is fixed per clip."""
    W, H = res
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    def math(op, a=None, b=None, va=None, vb=None):
        m = N("ShaderNodeMath"); m.operation = op
        if a is not None: L(a, m.inputs[0])
        elif va is not None: m.inputs[0].default_value = va
        if b is not None: L(b, m.inputs[1])
        elif vb is not None: m.inputs[1].default_value = vb
        return m.outputs[0]

    def vmath(op, a=None, b=None, vb=None):
        m = N("ShaderNodeVectorMath"); m.operation = op
        if a is not None: L(a, m.inputs[0])
        if b is not None: L(b, m.inputs[1])
        elif vb is not None: m.inputs[1].default_value = vb
        return m.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH") else "Vector"]

    out = N("ShaderNodeOutputMaterial")
    diff = N("ShaderNodeBsdfDiffuse"); diff.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = N("ShaderNodeShaderToRGB"); L(diff.outputs[0], s2r.inputs[0])
    bw = N("ShaderNodeRGBToBW"); L(s2r.outputs["Color"], bw.inputs[0])
    tone = bw.outputs[0]
    tc = N("ShaderNodeTexCoord")
    win = tc.outputs["Window"]
    # pixel coordinates
    px = vmath("MULTIPLY", win, vb=(W, H, 0))

    def noise(scale, detail=4.0):
        n = N("ShaderNodeTexNoise"); n.noise_dimensions = "4D"
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.6
        L(win, n.inputs["Vector"])
        return n, math("SUBTRACT", n.outputs["Fac"], vb=0.5)          # roughly [-0.5, 0.5]
    n_edge, edge = noise(9.0, 6.0)
    n_jit, jit = noise(2.0, 2.0)       # stroke waviness   (static in time: no TV-static flicker)
    n_brk, brk = noise(3.0, 1.0)       # occasional gaps   (static)
    n_pat, pat = noise(1.2, 1.0)       # patch-wise angle jitter (static)
    n_wid, wid = noise(7.0, 2.0)       # stroke width along strokes (rough)
    n_ph, ph = noise(0.3, 1.0)         # near-uniform sideways shift of the strokes (boil)
    # -- solid masses: tone + noise below threshold
    t_noisy = math("ADD", tone, math("MULTIPLY", edge, vb=args.edge_noise * (1 + args.rough)))
    is_mass = math("LESS_THAN", t_noisy, vb=args.threshold)                       # 1 = black
    # -- hatch direction: screen-space surface normal blended with a fixed diagonal
    vt = N("ShaderNodeVectorTransform"); vt.vector_type = "NORMAL"
    vt.convert_from, vt.convert_to = "WORLD", "CAMERA"
    geo = N("ShaderNodeNewGeometry"); L(geo.outputs["Normal"], vt.inputs["Vector"])
    n2 = vmath("MULTIPLY", vt.outputs["Vector"], vb=(1, 1, 0))
    n2 = vmath("NORMALIZE", n2)
    diag = (0.7071, 0.7071, 0.0)
    sgn = math("SIGN", vmath("DOT_PRODUCT", n2, vb=diag))
    sc_node = N("ShaderNodeVectorMath"); sc_node.operation = "SCALE"
    L(vmath("NORMALIZE", vmath("MULTIPLY", vt.outputs["Vector"], vb=(1, 1, 0))), sc_node.inputs[0])
    L(sgn, sc_node.inputs["Scale"])
    mix = N("ShaderNodeMix"); mix.data_type = "VECTOR"
    n2len = vmath("LENGTH", vmath("MULTIPLY", vt.outputs["Vector"], vb=(1, 1, 0)))
    # Follow the form only towards the outline (|n2| 0.55 -> 0.9); facing the camera, use the steady diagonal.
    # (Following it further in bent the strokes into bullseye rings on heads and shoulders.)
    ramp = math("DIVIDE", math("SUBTRACT", n2len, vb=0.55), vb=0.35)
    follow = math("MULTIPLY", math("MAXIMUM", math("MINIMUM", ramp, vb=1.0), vb=0.0), vb=args.hatch_follow)
    L(follow, mix.inputs["Factor"])
    vin = [i for i in mix.inputs if i.type == "VECTOR"]       # A, B vector sockets (by type: indices vary by version)
    vin[0].default_value = diag
    L(sc_node.outputs["Vector"], vin[1])
    vout = next(o for o in mix.outputs if o.type == "VECTOR")
    d = vmath("NORMALIZE", vout)
    # Snap the direction to a few angles (with a slow patch-wise jitter): coherent patches of parallel strokes that
    # change angle where the form turns, instead of a direction field that flips at every small wrinkle.
    sep = N("ShaderNodeSeparateXYZ"); L(d, sep.inputs[0])
    ang = math("ARCTAN2", sep.outputs["Y"], sep.outputs["X"])
    ang = math("ADD", ang, math("MULTIPLY", pat, vb=0.9))
    step = args.hatch_step * 3.141592653589793 / 180.0
    q = math("MULTIPLY", math("ROUND", math("DIVIDE", ang, vb=step)), vb=step)
    comb_d = N("ShaderNodeCombineXYZ")
    L(math("COSINE", q), comb_d.inputs[0]); L(math("SINE", q), comb_d.inputs[1])
    d = comb_d.outputs[0]
    # stripe coordinate along d, with a low-frequency wobble so strokes aren't ruler-straight
    u = math("DIVIDE", vmath("DOT_PRODUCT", px, d), vb=args.hatch_spacing)
    u = math("ADD", u, math("MULTIPLY", jit, vb=0.55 + 0.8 * args.rough))
    u = math("ADD", u, math("MULTIPLY", ph, vb=2.0 * args.boil))             # strokes re-placed between drawings
    stripe = math("MULTIPLY", math("ABSOLUTE", math("SUBTRACT", math("FRACT", u), vb=0.5)), vb=2.0)  # 1 at line
    # stroke width grows as the tone darkens inside the band; zero outside it
    lo, hi = args.threshold, args.threshold + args.hatch_band
    dark = math("DIVIDE", math("SUBTRACT", va=hi, b=tone), vb=hi - lo)              # 0 at hi .. 1 at lo
    dark = math("MINIMUM", math("MAXIMUM", dark, vb=0.0), vb=1.0)
    width = math("ADD", math("MULTIPLY", math("POWER", dark, vb=1.2), vb=0.36 * args.hatch_scale),
                 vb=0.16 * args.hatch_scale)  # share of the spacing: thin in half-tones, heavier near black
    width = math("MAXIMUM", math("MULTIPLY", width, b=math("ADD", va=1.0, b=math("MULTIPLY", wid, vb=1.6 * args.rough))),
                 vb=0.0)                                                            # uneven pressure along strokes
    on_line = math("GREATER_THAN", stripe, b=math("SUBTRACT", va=1.0, b=width))
    breaks = math("GREATER_THAN", brk, vb=-0.45 + 0.25 * args.rough)               # short gaps along strokes
    in_band = math("GREATER_THAN", dark, vb=0.0)
    is_hatch = math("MULTIPLY", math("MULTIPLY", on_line, b=breaks), b=in_band)
    ink_amt = math("MAXIMUM", is_mass, b=is_hatch)                                  # 1 = ink
    if backface_ink:
        ink_amt = math("MAXIMUM", ink_amt, b=geo.outputs["Backfacing"])             # insides of hood/cloak: black
    val = math("SUBTRACT", va=1.0, b=ink_amt)
    val = math("MAXIMUM", val, vb=0.03)
    if args.debug_tone:
        val = math("MULTIPLY", tone, vb=0.5)    # 0..2 tone shown as 0..1 grey
    emit = N("ShaderNodeEmission")
    comb = N("ShaderNodeCombineColor")
    for i in range(3):
        L(val, comb.inputs[i])
    L(comb.outputs[0], emit.inputs["Color"])
    L(emit.outputs[0], out.inputs["Surface"])
    # on twos: new noise every 2 output frames, constant in between
    sc = bpy.context.scene
    tstep = 2 * SRC_FPS / OUT_FPS
    # Hatch noise: fixed per clip, unless --boil: then each held drawing moves W by boil x delta. Small W steps give a
    # partly correlated pattern (strokes shift and re-wobble a little); a step of ~1+ is a fresh pattern.
    deltas = {n_jit: 0.6, n_brk: 0.8, n_pat: 0.35, n_wid: 0.8, n_ph: 3.0}
    for j, (n, dlt) in enumerate(deltas.items()):
        k, f = 0, float(sc.frame_start)
        n.inputs["W"].default_value = args.seed * 101.0 + 50.0 + j * 13.7
        while args.boil > 0 and f <= sc.frame_end + tstep:
            n.inputs["W"].default_value = args.seed * 101.0 + 50.0 + j * 13.7 + k * dlt * args.boil
            n.inputs["W"].keyframe_insert("default_value", frame=f)
            k += 1
            f += tstep
    k, f = 0, float(sc.frame_start)                         # mass edges: redrawn on twos
    while f <= sc.frame_end + tstep:
        n_edge.inputs["W"].default_value = args.seed * 101.0 + k * 7.31
        n_edge.inputs["W"].keyframe_insert("default_value", frame=f)
        k += 1
        f += tstep
    return mat


def set_constant_interp(nt) -> None:
    act = nt.animation_data.action if nt.animation_data else None
    if act is None:
        return
    try:
        fcs = [fc for layer in act.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]
    except AttributeError:
        fcs = list(act.fcurves)
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


def setup_render(args, target: Vector, fig_h: float) -> None:
    """fig_h: height of the region to frame (m); target: its centre."""
    sc = bpy.context.scene
    w, h = (int(v) for v in args.res.split("x"))
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    try:
        sc.eevee.taa_render_samples = args.samples
    except AttributeError:
        pass
    # World: no ambient light, so unlit sides go fully black (the dramatic masses).
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    # Sun
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 4.0
    sun.angle = math.radians(2.0)
    so = bpy.data.objects.new("Sun", sun)
    sc.collection.objects.link(so)
    az, el = math.radians(args.cam_az + args.light_rel), math.radians(args.light_el)
    light_dir = -Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))  # same azimuth convention as the camera
    so.rotation_euler = light_dir.to_track_quat("-Z", "Y").to_euler()
    # Camera on a circle around the figure (walk direction is -Y; az 0 = in front of it).
    cam = bpy.data.cameras.new("Cam")
    cam.sensor_fit = "VERTICAL"
    cam.sensor_height = 24.0
    cam.lens = 50.0
    co = bpy.data.objects.new("Cam", cam)
    sc.collection.objects.link(co)
    vis_h = fig_h / args.fill                                           # metres visible vertically
    d = vis_h / (2 * math.tan(math.atan(cam.sensor_height / (2 * cam.lens))))
    a, e = math.radians(args.cam_az), math.radians(args.cam_el)
    co.location = target + Vector((d * math.sin(a) * math.cos(e), -d * math.cos(a) * math.cos(e), d * math.sin(e)))
    co.rotation_euler = (target - co.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    # Freestyle pen lines
    sc.render.use_freestyle = True
    sc.render.line_thickness_mode = "ABSOLUTE"
    vl = sc.view_layers[0]
    fs = vl.freestyle_settings
    fs.crease_angle = math.radians(155)   # catch cloth folds, not just hard edges
    fs.use_smoothness = True
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("Lines")
    for attr in ("select_silhouette", "select_border", "select_crease", "select_contour",
                 "select_external_contour", "select_suggestive_contour") + (("select_ridge_valley",) if args.ridges else ()):
        if hasattr(ls, attr):
            setattr(ls, attr, True)
    if ls.linestyle is None:
        ls.linestyle = bpy.data.linestyles.new("Pen")
    st = ls.linestyle
    st.color = (0.02, 0.02, 0.02)
    st.thickness = args.line
    st.chaining = "PLAIN"
    st.caps = "ROUND"
    st.use_length_min = True                     # fewer, longer strokes: drop the tiny dashes
    st.length_min = args.min_stroke
    cal = st.thickness_modifiers.new("Nib", "CALLIGRAPHY")   # broad-nib pen: thick/thin by stroke direction
    cal.thickness_min = args.line * 0.5
    cal.thickness_max = args.line * 1.9
    cal.orientation = math.radians(60)
    tn = st.thickness_modifiers.new("Pressure", "NOISE")
    tn.amplitude = args.line * (0.45 + 0.5 * args.rough)
    tn.period = 40.0 - 25.0 * args.rough
    tn.seed = args.seed
    tn.blend = "ADD"
    gn = st.geometry_modifiers.new("Wobble", "PERLIN_NOISE_1D")
    gn.amplitude = 1.3 + 2.2 * args.rough
    gn.frequency = 3.0 + 6.0 * args.rough
    gn.seed = args.seed
    if args.rough > 0:                                   # quick pen lines overshoot their ends
        st.geometry_modifiers.new("Overshoot", "BACKBONE_STRETCHER").backbone_length = 7.0 * args.rough
    if args.boil > 0:                                    # re-seeded per held drawing in the render loop
        bj = st.geometry_modifiers.new("BoilJitter", "PERLIN_NOISE_1D")
        bj.amplitude = 2.5 * args.boil
        bj.frequency = 8.0
        bp = st.thickness_modifiers.new("BoilPressure", "NOISE")
        bp.amplitude = args.line * 0.4 * args.boil
        bp.period = 20.0
        bp.blend = "ADD"
    st.geometry_modifiers.new("Tips", "TIP_REMOVER").tip_length = 3.0


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    arm, bodies = import_fbx(os.path.expanduser(args.fbx))
    coded = args.coded != "none"
    if coded:
        args.loop, args.start_mode = "0", "uniform"   # coded offsets are keyed to clip time on a plain one-shot base
    sc = bpy.context.scene
    sc.render.fps = int(SRC_FPS)
    n_src = (args.frames - 1) * SRC_FPS / OUT_FPS
    clip_dur = n_src / SRC_FPS
    f0, f1, looping, stretch = prepare_action(arm, args.loop, args.preroll,
                                              min_dur=0.0 if coded else clip_dur - args.max_hold)
    dur = (f1 - f0) / SRC_FPS
    # Valid start range (s, relative to the motion's first frame). Loops: anywhere in the cycle. One-shots: keep the
    # clip inside the motion; if it is still shorter than the clip (after slowing down), start early (during the
    # preroll hold) so the whole motion is in the clip. Keep >= 20 frames of preroll to settle.
    if looping:
        lo, hi = 0.0, dur
    else:
        lo = max(min(0.0, dur - clip_dur), -(args.preroll - 20) / SRC_FPS)
        hi = max(0.0, dur - clip_dur)
    if coded:   # the idle is only a base pose: start near its beginning. The cloth is simulated from the motion's
        hi = min(hi, lo + 1.5)   # first frame, so a late start costs ~15 s/frame of cloth sim on Sol's CPUs (Dec 4 pilot)
    base_f = f0 + args.preroll                         # where the motion's first frame sits (one-shots are shifted)
    if args.start_frac is not None:
        if args.start_mode == "active" and hi - lo > 1.0 / SRC_FPS:
            # Long motions have pauses: choose among windows with >= half the most-moving window's pose change.
            e = motion_energy(arm, base_f + lo * SRC_FPS, base_f + hi * SRC_FPS + n_src)
            starts = np.arange(lo, hi + 1e-6, 1.0 / SRC_FPS)
            n = int(round(n_src))
            win = np.array([e[int(round((st - lo) * SRC_FPS)):int(round((st - lo) * SRC_FPS)) + n].sum() for st in starts])
            cand = starts[win >= 0.5 * win.max()]
            args.start = round(float(cand[min(int(args.start_frac * len(cand)), len(cand) - 1)]), 3)
            print(f"active windows: {len(cand)}/{len(starts)} candidate starts")
        else:
            args.start = round(lo + args.start_frac * (hi - lo), 3)
    elif not looping and not lo <= args.start <= hi:
        print(f"WARN start {args.start}s outside [{lo:.2f}, {hi:.2f}]s for a one-shot motion; clamping")
        args.start = min(max(args.start, lo), hi)
    if not looping and dur < clip_dur - 1e-6:
        print(f"WARN one-shot motion ({dur:.2f}s) is shorter than the clip ({clip_dur:.2f}s): it holds still "
              f"for {clip_dur - dur:.2f}s, split before/after")
    print(f"motion: {'loop' if looping else 'one-shot'}, {dur:.2f}s; clip starts at {args.start}s")
    # Start the simulation at f0 and the clip `preroll` frames later (loops: CYCLES modifiers; one-shots: the
    # first pose holds during the preroll). Blender's cloth cache can't start before frame 1, so a negative
    # preroll would silently skip settling.
    clip_start = base_f + args.start * SRC_FPS
    if coded:
        apply_coded(arm, args, clip_start)
    # Highest head point during the clip (sitting -> standing rises out of a frame set on the first pose).
    sc.frame_set(int(f0))
    top0 = bone_world(arm, "mixamorig:HeadTop_End").z
    top_max = top0
    for f in range(int(clip_start), int(math.ceil(clip_start + n_src)) + 1, 2):
        sc.frame_set(f)
        top_max = max(top_max, bone_world(arm, "mixamorig:HeadTop_End").z)
    sc.frame_start = int(f0)
    sc.frame_end = int(math.ceil(clip_start + n_src)) + 1
    sc.frame_set(sc.frame_start)
    add_colliders(bodies)
    if args.floor:
        add_floor(bodies)
    res = tuple(int(v) for v in args.res.split("x"))
    mat = ink_material(args, res)
    hair_mat = ink_material(args, res, backface_ink=False, name="InkHair")   # ribbons twist: both sides shaded
    set_constant_interp(mat.node_tree)
    objs = list(bodies)
    if args.stick != "none":   # before any cloth exists: finding the gripping hand steps through frames
        objs.append(make_stick(arm, args.stick, feet_z(bodies)))
    if args.cloak:
        objs.append(make_cloak(arm, args.cloak_len, args.cloak_open, ground=feet_z(bodies), bodies=bodies))
    hood_top = None
    if args.hood and args.head != "bare":
        hood = make_hood(arm, face=args.head == "face")
        objs.append(hood)
        hood_top = hood["top_z"]
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
    for kind, on in (("beard", args.beard), ("hair", args.hair)):
        if on:
            h = make_strands(arm, args, kind)
            h.data.materials.clear()
            h.data.materials.append(hair_mat)
    sc.frame_set(int(sc.frame_start))   # no jump ahead: skipping uncached cloth frames broke the pins with several cloth objects
    hips = bone_world(arm, "mixamorig:Hips")
    fig_h = (hood_top if hood_top else bone_world(arm, "mixamorig:HeadTop_End").z) + 0.06
    if args.framing == "full":
        fig_h += max(0.0, top_max - top0)
        setup_render(args, Vector((hips.x, hips.y, fig_h * 0.5)), fig_h)
    else:  # frame from the top of the head down to the waist (half) or the chest (bust)
        span = max(fig_h - hips.z + 0.15, 0.9) if args.framing == "half" else 0.75   # min: bent-over figures
        head = bone_world(arm, "mixamorig:Head")
        setup_render(args, Vector((head.x, head.y, fig_h - span * 0.5)), span)
    print(f"framing: {args.framing} fig_h={fig_h:.2f} hips_z={hips.z:.2f} cam={tuple(round(v, 2) for v in sc.camera.location)}")
    # QA: the cloak must stay on his shoulders. Track the shoulder rings in the chest bone's frame; if their median
    # point moves > ~10 cm off where it was built, the cloak slid off or was pushed into the body (Dec 4 pilot).
    cloak_obj = bpy.data.objects.get("Cloak")
    qa_rest, slip_max = None, 0.0
    if cloak_obj is not None:
        dg = bpy.context.evaluated_depsgraph_get()
        chest = arm.matrix_world @ arm.pose.bones["mixamorig:Spine2"].matrix
        ev = cloak_obj.evaluated_get(dg)
        a, b = cloak_obj["qa_verts"]
        qa_rest = [chest.inverted() @ (ev.matrix_world @ ev.data.vertices[i].co) for i in range(a, b)]

    def cloak_slip() -> float:
        dg = bpy.context.evaluated_depsgraph_get()
        chest = arm.matrix_world @ arm.pose.bones["mixamorig:Spine2"].matrix
        ev = cloak_obj.evaluated_get(dg)
        a = cloak_obj["qa_verts"][0]
        return float(np.median([((ev.matrix_world @ ev.data.vertices[a + j].co) - chest @ r).length
                                for j, r in enumerate(qa_rest)]))
    # Step every source frame in order (the cloth sim needs it); render the 16 fps subset.
    want = {int(round(clip_start + k * SRC_FPS / OUT_FPS)): k for k in range(args.frames)}
    track = os.environ.get("INK_TRACK")
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        if track:
            for o in (bpy.data.objects.get(n) for n in ("Cloak", "Hood", "Beard")):
                if o is not None:
                    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    zs = [(e.matrix_world @ v.co).z for v in e.data.vertices]
                    print("TRACK", f, o.name, f"z[{min(zs):.2f},{max(zs):.2f}]")
        if f in want:
            if args.boil > 0:                            # outlines: fresh jitter for each held drawing (on twos)
                st = sc.view_layers[0].freestyle_settings.linesets[0].linestyle
                held = want[f] // 2
                for m in list(st.geometry_modifiers) + list(st.thickness_modifiers):
                    if m.name.startswith("Boil"):
                        m.seed = args.seed * 1000 + held
            if qa_rest is not None:
                slip_max = max(slip_max, cloak_slip())
            sc.render.filepath = os.path.join(args.out, "frames", f"{want[f]:05d}.png")
            bpy.ops.render.render(write_still=True)
    with open(os.path.join(args.out, "params.json"), "w") as fh:
        json.dump({**vars(args), "src_frames": [f0, f1], "looping": looping, "duration_s": round(dur, 3),
                   "stretch": round(stretch, 3), "qa": {"cloak_slip_max_m": round(slip_max, 3)}}, fh,
                  indent=2)
    print(f"qa: cloak slip max {slip_max:.3f} m")
    print("DONE", args.out)


if __name__ == "__main__":
    main()

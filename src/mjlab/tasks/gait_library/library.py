"""Declarative gait-library specs for the library-tracking controllers (single source of truth).

Each library controller (env) tracks a curated subset of an mj-nlp master gait grid
(``<gait_root>/gait_library_<family>/``), converted to mjlab tracking npz. A
:class:`LibrarySpec` names that subset -- per source family, an axis-equality filter on
the twist label ``[vx, vy, wz]`` -- plus whether to append a zero-twist idle clip, and
where its grids come from: the crawl grids are ``examples/g1_gait`` at 200 Hz with the
prone idle pose, the upright walk grids are ``examples/g1_mimic_periodic/library`` at
100 Hz with a standing one. A spec's clips share one period unless it is ``ragged`` (see
``MergeSource``), which mixes strides in one loader.

``scripts/build_library.py`` reads these specs to (re)build ``<name>_tracking/``; the env configs
read their ``MOTION_DIR`` from the SAME spec (``LIBRARY_SPECS[key].tracking_dir``), so the
selection and the env can never drift. Central registry: add a controller by adding one entry here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

import mjlab

# mjlab repo root and its G1 trajectories dir (where the built libraries live).
_MJLAB_ROOT = Path(mjlab.MJLAB_SRC_PATH).parent.parent
_TRAJ_DIR = _MJLAB_ROOT / "trajectories" / "g1"
_LIB_DIR = _TRAJ_DIR / "library"  # gait libraries (staged + tracking) live here
# Master gait grids live in the sibling mj-nlp repo (override with build_library --gait-root).
_MJNLP_ROOT = _MJLAB_ROOT.parent / "mj-nlp"
DEFAULT_GAIT_ROOT = _MJNLP_ROOT / "examples" / "g1_gait"  # crawl grids, 200 Hz
WALK_GAIT_ROOT = (
  _MJNLP_ROOT / "examples" / "g1_mimic_periodic" / "library"
)  # upright, 100 Hz
# Idle pose -> zero-twist stop clip (same csv used to re-center the crawl action space). As with
# the crawl, the idle csv lives INSIDE a staged library folder; build_library only clears that
# folder's npz copies on a rebuild, so the csv survives.
DEFAULT_IDLE_CSV = _LIB_DIR / "crawl_ff_loop_180_R_001__A229_library" / "qpos_idle.csv"
# The upright WALK and JOG grids are both written by mj-nlp's g1_mimic_periodic library driver into
# the same folder -- the family name (gait_library_<family>) is what separates them.
PERIODIC_GAIT_ROOT = WALK_GAIT_ROOT
# Standing idle for the jog library. The jog stop is the same static stand the walk library uses;
# replace this csv if the jog task should rest in a different (e.g. ready-stance) pose.
JOG_IDLE_CSV = _LIB_DIR / "jog_unicycle_library" / "qpos_idle.csv"
# Robust walk, run and sprint grids (each stride solved against rough terrain, CVaR over
# sphere tiles), as families walk_fwd_robust / run_fwd_robust / sprint_fwd_robust of the
# sibling g1-gait-library repo.
ROBUST_GAIT_ROOT = _MJLAB_ROOT.parent / "g1-gait-library"
# The jog library's own phase reference (straight, mid-speed); run and sprint align to it.
JOG_PHASE_REF = _LIB_DIR / "jog_unicycle_tracking" / "jog_fwd_vx+1000_vy+000_wz+000.npz"
# The unicycle WALK keeps its own copy of the same standing pose, so its staging folder is
# self-contained like the jog's and a rebuild of one library never touches another's idle.
WALK_UNICYCLE_IDLE_CSV = _LIB_DIR / "walk_unicycle_library" / "qpos_idle.csv"

# The 29 actuated G1 joints in the order the mj-nlp ``state = [qpos | qvel]`` stores them, i.e.
# qpos columns 7:36 of every library clip and of a ``qpos_idle.csv`` row. The converter
# (scripts/library_to_npz.py) and the env configs that read an idle csv all key off this tuple.
QPOS_JOINT_ORDER = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)


def load_idle_qpos(
  idle_csv: Path,
) -> tuple[
  tuple[float, float, float], tuple[float, float, float, float], dict[str, float]
]:
  """One ``qpos_idle.csv`` row -> (base pos, base quat wxyz, {joint name: angle}).

  The joint dict is keyed by :data:`QPOS_JOINT_ORDER`, ready for ``InitialStateCfg.joint_pos``
  so an env can start (and centre its zero action) on the same pose its idle clip tracks."""
  qpos = np.loadtxt(idle_csv, delimiter=",").reshape(-1)
  if qpos.shape[0] != 7 + len(QPOS_JOINT_ORDER):
    raise ValueError(
      f"{idle_csv}: expected {7 + len(QPOS_JOINT_ORDER)} columns "
      f"[pos(3) | quat wxyz(4) | joints({len(QPOS_JOINT_ORDER)})], got {qpos.shape[0]}"
    )
  pos = tuple(float(v) for v in qpos[0:3])
  quat = tuple(float(v) for v in qpos[3:7])
  joints = {n: float(v) for n, v in zip(QPOS_JOINT_ORDER, qpos[7:], strict=True)}
  return pos, quat, joints  # type: ignore[return-value]


@dataclass(frozen=True)
class Source:
  """One master-grid family + an axis-equality filter on its per-clip twist label.

  ``keep`` maps twist axis name (``"vx"``/``"vy"``/``"wz"``) to the value a clip must have (within
  ``tol``) to be selected; an empty ``keep`` takes the whole family. Filtering reads the ``twist``
  array stored in each npz (robust -- not filename parsing).

  ``decimate`` takes every n-th frame while staging, so families solved at different sim_dt can
  share one spec: a spec carries ONE ``input_fps`` for every clip it stages, and the converter
  resamples all of them off that single rate. Decimating to the common (lowest) rate is exact
  rather than lossy -- the converter lands on a 50 Hz grid by interpolation, so at an integer ratio
  the blend weight is zero and it selects source frames; 200 -> 100 -> 50 picks the same frames as
  200 -> 50. Prefer it over interpolating a slower family UP, which would invent frames."""

  family: str
  keep: dict[str, float] = field(default_factory=dict)
  tol: float = 1e-6
  decimate: int = 1


@dataclass(frozen=True)
class MergeSource:
  """Select clips from an ALREADY-BUILT library's ``tracking_dir`` by twist band.

  The alternative to :class:`Source`, which stages and converts from the mj-nlp master
  grids. A merge spec assembles a new library by COPYING converted clips out of existing
  ones, so the clips are bit-identical to the libraries they came from and no
  re-conversion (or mj-nlp checkout) is needed. Use it to carve two families into
  disjoint twist regions and stack them.

  Bands are inclusive ``(lo, hi)`` on the clip's twist label, applied per mode because
  the modes live on different axes: ``fwd_vx``/``bck_vx`` filter the moving clips (``vx
  != 0``, whatever their ``wz``), ``pivot_wz`` filters the in-place pivots (``vx == 0,
  wz != 0``) on ``|wz|``. ``None`` drops that mode entirely. ``idle`` takes the source
  library's zero-twist clip; exactly one merge source of a spec should set it."""

  spec: str  # key into LIBRARY_SPECS
  fwd_vx: tuple[float, float] | None = None
  bck_vx: tuple[float, float] | None = None
  pivot_wz: tuple[float, float] | None = None  # on |wz|
  idle: bool = False


@dataclass(frozen=True)
class LibrarySpec:
  """A controller's tracking library: master-grid ``sources`` OR ``merges`` of built
  libraries, plus an optional idle clip.

  ``name`` is the on-disk stem: ``<name>_library`` (staged inputs) -> ``<name>_tracking``
  (converted output the env loads). ``gait_root``/``input_fps`` say where the master grids are
  and how they are sampled; ``idle_csv``/``idle_name`` give the stop pose and the converted idle
  clip's filename. Clips share one period unless ``ragged``. A merge spec has no
  ``<name>_library`` dir and ignores the staging fields (``gait_root``, ``input_fps``,
  ``idle_csv``, ``idle_name``); ``__post_init__`` rejects setting them."""

  name: str
  sources: tuple[Source, ...] = ()
  merges: tuple[MergeSource, ...] = ()
  """Assemble from already-built libraries instead of the master grids (see
  :class:`MergeSource`). Mutually exclusive with ``sources``."""
  ragged: bool = False
  """Clips may have DIFFERENT frame counts, i.e. the families mixed here have different
  strides. The loader pads to the longest and plays each clip against its own length, so
  every gait keeps its native period. Leave False for a single-period library: the build
  then fails on a mixed one."""
  idle: bool = True
  align_phase: bool = True
  """Roll every clip onto one reference clip's gait phase (``library_to_npz``). The
  foot-height correlation it uses assumes an upright gait; the crawl specs turn it off."""
  phase_ref: Path | None = None
  """A built tracking clip to align to instead of the in-library reference, so libraries
  built separately (jog, run, sprint) share one phase origin and foot order."""
  gait_root: Path = (
    DEFAULT_GAIT_ROOT  # master grids: <gait_root>/gait_library_<family>/
  )
  idle_csv: Path = DEFAULT_IDLE_CSV  # one qpos row -> the zero-twist stop clip
  input_fps: float = 200.0  # sample rate of the master-grid clips (crawl 200, walk 100)
  idle_name: str = "crawl_fwd_vx_000.npz"  # converted idle clip's filename

  def __post_init__(self) -> None:
    if bool(self.sources) == bool(self.merges):
      raise ValueError(f"spec '{self.name}' needs exactly one of sources or merges")
    if self.merges:
      defaults = {f.name: f.default for f in fields(self)}
      inert = (
        "gait_root",
        "input_fps",
        "idle_csv",
        "idle_name",
        "align_phase",
        "phase_ref",
      )
      changed = [k for k in inert if getattr(self, k) != defaults[k]]
      if changed:
        raise ValueError(
          f"spec '{self.name}' is a merge; {changed} are staging fields it ignores"
        )
      if self.idle and sum(m.idle for m in self.merges) != 1:
        raise ValueError(
          f"spec '{self.name}': exactly one MergeSource must set idle=True"
        )

  @property
  def library_dir(self) -> Path:
    """Staged-inputs dir (mj-nlp [qpos|qvel] schema) the converter reads."""
    return _LIB_DIR / f"{self.name}_library"

  @property
  def tracking_dir(self) -> Path:
    """Converted tracking-npz dir the env's ``MOTION_DIR`` points at."""
    return _LIB_DIR / f"{self.name}_tracking"


# ---- central registry: one entry per library controller -----------------------------------------

LIBRARY_SPECS: dict[str, LibrarySpec] = {
  # Omnidirectional crawl: ALL directions -- full forward + backward grids + in-place turns.
  "omni": LibrarySpec(
    name="crawl_omni",
    sources=(
      Source("crawl_fwd"),  # full forward grid (vx>0, + crab + curve)
      Source("crawl_bck"),  # full backward grid (vx<0)
      Source("crawl_turn_pos"),  # in-place left turns
      Source("crawl_turn_neg"),  # in-place right turns
    ),
    align_phase=False,
  ),
  # Differential-drive crawl (tank): straight forward + backward columns + in-place turns.
  "diffdrive": LibrarySpec(
    name="crawl_diffdrive",
    sources=(
      Source("crawl_fwd", keep={"vy": 0.0, "wz": 0.0}),
      Source("crawl_bck", keep={"vy": 0.0, "wz": 0.0}),
      Source("crawl_turn_pos"),
      Source("crawl_turn_neg"),
    ),
    align_phase=False,
  ),
  # UNICYCLE JOGGING: 2-D (vx, wz) arcs + vx = 0 pivots; every family at 10 ms on a 0.85 s stride
  # (42.5 frames at 50 Hz, stretched onto 43). `family` must match mj-nlp's gait_library_<family>.
  "jog_unicycle": LibrarySpec(
    name="jog_unicycle",
    sources=(
      Source("jog_fwd", keep={"vy": 0.0}),  # vx>0 x wz sweep (wz=0 = straight)
      Source("jog_bck", keep={"vy": 0.0}),  # vx<0 x wz sweep
      Source("walk_turn_pos_fast", keep={"vx": 0.0, "vy": 0.0}),  # in-place left pivots
      Source(
        "walk_turn_neg_fast", keep={"vx": 0.0, "vy": 0.0}
      ),  # in-place right pivots
    ),
    gait_root=PERIODIC_GAIT_ROOT,
    idle_csv=JOG_IDLE_CSV,
    input_fps=100.0,  # every family's rate (sim_dt 10 ms)
    idle_name="jog_idle.npz",
  ),
  # Forward run (0.74 s, 37 fr) and sprint (0.63 s, 32 fr) arcs, phase-aligned to the jog's
  # reference clip so all three share one foot order. Build after jog_unicycle.
  "run_fwd": LibrarySpec(
    name="run_fwd",
    sources=(Source("run_fwd", keep={"vy": 0.0}),),
    idle=False,
    phase_ref=JOG_PHASE_REF,
    gait_root=PERIODIC_GAIT_ROOT,
    input_fps=100.0,
  ),
  "sprint_fwd": LibrarySpec(
    name="sprint_fwd",
    sources=(Source("sprint_fwd", keep={"vy": 0.0}),),
    idle=False,
    phase_ref=JOG_PHASE_REF,
    gait_root=PERIODIC_GAIT_ROOT,
    input_fps=100.0,
  ),
  # The robust run (vx 1.5-2.5) and sprint (2.5-2.8) grids, built like the two above:
  # same strides, aligned to the jog's reference clip. Build after jog_unicycle.
  "run_fwd_robust": LibrarySpec(
    name="run_fwd_robust",
    sources=(Source("run_fwd_robust", keep={"vy": 0.0}),),
    idle=False,
    phase_ref=JOG_PHASE_REF,
    gait_root=ROBUST_GAIT_ROOT,
    input_fps=100.0,
  ),
  "sprint_fwd_robust": LibrarySpec(
    name="sprint_fwd_robust",
    sources=(Source("sprint_fwd_robust", keep={"vy": 0.0}),),
    idle=False,
    phase_ref=JOG_PHASE_REF,
    gait_root=ROBUST_GAIT_ROOT,
    input_fps=100.0,
  ),
  # UNICYCLE WALKING: the jog spec's shape on the 1.4 s walk grids (100 Hz, no decimation),
  # phase-aligned to the jog's reference clip so walk<->jog switches keep the foot order.
  "walk_unicycle": LibrarySpec(
    name="walk_unicycle",
    sources=(
      Source("walk_fwd", keep={"vy": 0.0}),  # vx>0 x wz sweep (wz=0 = straight)
      Source("walk_bck", keep={"vy": 0.0}),  # vx<0 x wz sweep
      Source("walk_turn_pos", keep={"vx": 0.0, "vy": 0.0}),  # in-place left pivots
      Source("walk_turn_neg", keep={"vx": 0.0, "vy": 0.0}),  # in-place right pivots
    ),
    phase_ref=JOG_PHASE_REF,
    gait_root=PERIODIC_GAIT_ROOT,
    idle_csv=WALK_UNICYCLE_IDLE_CSV,
    input_fps=100.0,
    idle_name="walk_idle.npz",
  ),
  # The robust forward walk grid (vx 0.5-0.8, wz +-0.5), built like walk_fwd inside
  # "walk_unicycle": same 1.4 s stride, aligned to the jog's reference clip.
  "walk_fwd_robust": LibrarySpec(
    name="walk_fwd_robust",
    sources=(Source("walk_fwd_robust", keep={"vy": 0.0}),),
    idle=False,
    phase_ref=JOG_PHASE_REF,
    gait_root=ROBUST_GAIT_ROOT,
    input_fps=100.0,
  ),
  # ROBUST UNICYCLE WALKING: "walk_unicycle" with its forward arcs replaced by the robust
  # walk, which stops at 0.8 m/s. Backward arcs, pivots and idle are the regular walk's;
  # one 1.4 s stride throughout, so not ragged. Build after walk_unicycle, walk_fwd_robust.
  "walk_unicycle_robust": LibrarySpec(
    name="walk_unicycle_robust",
    merges=(
      MergeSource(
        spec="walk_unicycle",
        bck_vx=(-0.85, -0.45),
        pivot_wz=(0.0, 1.55),
        idle=True,
      ),
      MergeSource(spec="walk_fwd_robust", fwd_vx=(0.45, 0.85)),
    ),
  ),
  # WALK + JOG, TWO STRIDES IN ONE LIBRARY. The walk (T = 1.4 s, 70 frames) and jog (T =
  # 0.86 s, 43 frames) unicycle grids overlap on 121 grid nodes (+ the idle), so a
  # nearest-twist snap cannot tell them apart. This spec carves them into DISJOINT twist
  # regions, each family keeping the band around its own native (the gait the trajectory
  # optimizer actually solved; the rest of a grid is continuation away from it) and
  # giving up the extremes that reach into the other's territory:
  #
  #   mode      walk native   jog native   boundary    walk keeps     jog keeps
  #   forward   vx +0.742     vx +1.359    +0.95 *     +0.50..+0.90   +1.00..+1.50
  #   backward  vx -0.646     vx -0.817    -0.7315     -0.70..-0.50   -1.00..-0.80
  #   pivot     wz +-1.014    wz +-1.975   +-1.4945    0.50..1.45     1.50..2.00
  #
  # Bands are half-open [lo, hi). Boundaries are the midpoint between the two natives,
  # EXCEPT forward (*): the midpoint is +1.0505, which would orphan the jog grid's +1.00
  # node (walk's forward grid stops at +0.90, so nothing else covers it) and leave a 0.2
  # m/s hole. Snapping the cut into the gap between the grids keeps the merged vx axis
  # continuous. The result is 455 clips + 1 idle with ZERO overlapping twist labels and
  # no gap wider than the contributing grid's own step.
  #
  # Because the two families keep their native strides, this library is RAGGED: the
  # loader pads to 70 frames and wraps each clip at its own length, so a walk clip
  # cycles every 70 env steps and a jog clip every 43. The env steps at 50 Hz -- the
  # clips' own fps -- so one frame per step plays both at their native speed with no
  # resampling and no velocity rescaling.
  "walkjog_unicycle": LibrarySpec(
    name="walkjog_unicycle",
    merges=(
      MergeSource(
        spec="walk_unicycle",
        fwd_vx=(0.50, 0.95),
        bck_vx=(-0.7315, -0.45),  # hi exclusive: -0.45 keeps -0.50
        pivot_wz=(0.0, 1.4945),
        idle=True,  # the standing idle both families share
      ),
      MergeSource(
        spec="jog_unicycle",
        fwd_vx=(0.95, 1.60),
        bck_vx=(-1.10, -0.7315),
        pivot_wz=(1.4945, 2.10),
      ),
    ),
    ragged=True,
  ),
  # JOG + RUN + SPRINT, three strides in one library: the jog's arcs below 1.5 m/s plus its
  # backward arcs, pivots and idle; run from 1.5 and sprint from 2.5 m/s (half-open bands).
  "jogrunsprint": LibrarySpec(
    name="jogrunsprint",
    merges=(
      MergeSource(
        spec="jog_unicycle",
        fwd_vx=(0.45, 1.5),
        bck_vx=(-1.10, -0.45),
        pivot_wz=(0.0, 2.10),
        idle=True,
      ),
      MergeSource(spec="run_fwd", fwd_vx=(1.5, 2.5)),
      MergeSource(spec="sprint_fwd", fwd_vx=(2.5, 3.60)),
    ),
    ragged=True,
  ),
  # JOG + ROBUST RUN: the jog part of "jogrunsprint", then the robust run up to its top
  # node (2.5 m/s, kept: no sprint above it).
  "jogrun_robust": LibrarySpec(
    name="jogrun_robust",
    merges=(
      MergeSource(
        spec="jog_unicycle",
        fwd_vx=(0.45, 1.5),
        bck_vx=(-1.10, -0.45),
        pivot_wz=(0.0, 2.10),
        idle=True,
      ),
      MergeSource(spec="run_fwd_robust", fwd_vx=(1.5, 2.55)),
    ),
    ragged=True,
  ),
  # JOG + ROBUST RUN + ROBUST SPRINT: "jogrun_robust" with the 2.5 m/s column handed to the
  # robust sprint (half-open bands, as in "jogrunsprint"), which runs to 2.8 m/s.
  "jogrunsprint_robust": LibrarySpec(
    name="jogrunsprint_robust",
    merges=(
      MergeSource(
        spec="jog_unicycle",
        fwd_vx=(0.45, 1.5),
        bck_vx=(-1.10, -0.45),
        pivot_wz=(0.0, 2.10),
        idle=True,
      ),
      MergeSource(spec="run_fwd_robust", fwd_vx=(1.5, 2.5)),
      MergeSource(spec="sprint_fwd_robust", fwd_vx=(2.5, 2.85)),
    ),
    ragged=True,
  ),
}

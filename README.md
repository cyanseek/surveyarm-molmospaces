# SurveyArm

SurveyArm uses calibrated RGB-D cameras, joint feedback and geometric control to manipulate household objects in [MolmoSpaces](https://molmospaces.allen.ai/leaderboard/ms). A command verb selects a task-specific controller. The system uses no learned parameters, external perception service or language model.

**[Download the benchmark CSVs](SurveyArm.zip)** · [Per-episode records](episodes) · [Run settings and source hashes](runs.json) · [Verify the package](#verify-the-package)

## Simulation results

| Task | Successes | Rate | Houses | Actions | Reached the horizon without success |
|---|---:|---:|---:|---:|---:|
| [Close-v1](results/Close-v1.csv) | 912 / 915 | 99.67% | 41 | 50,064 | 3 |
| [Open-v1](results/Open-v1.csv) | 929 / 1,000 | 92.90% | 41 | 101,965 | 71 |

The results cover the complete tasks listed above. No aggregate or leaderboard position is claimed.

Each of the 1,915 benchmark entries is included once within its task. Evaluation stops at first success, so the end and oracle columns agree. The run records contain 152,029 executed actions. These are self-evaluations on the published tasks.

Open is a threshold task. The first articulation to reach 15% of its travel suffices. At the end of successful Open episodes the median opening was 15.98%. For Close, the median remaining opening at success was 11.83%. The [upstream implementation](https://github.com/allenai/molmospaces/blob/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3/molmo_spaces/tasks/opening_tasks.py#L68-L129) reports opening fraction for Open and one minus opening fraction for Close. Both [episode files](episodes) include the final value as `terminal_reward`.

Category sizes differ substantially. Drawer, Chestofdrawers and Stand account for 821 of 915 Close starts and 611 of 1,000 Open starts. The controller succeeded on 819 and 587 of those starts, respectively. Opening a hinged door was harder. It opened 10 of 22 targets in the Door category and none of the three clothes hampers. The per-category CSVs give the denominators for each result.

## How it works

- **Close** combines depth measurements across viewpoints. It estimates the panel or free edge and plans a push with a soft wrist orientation constraint. When a direct push is obstructed, it can move around the edge or change the height and approach side.
- **Open** ranks candidate pulls from protrusions and local geometry. During a pull, lateral deflection from the commanded path can indicate which way a hinge swings. The controller can adjust its path before the next segment.

The policy receives the language instruction, one external and one wrist RGB-D view at 624 × 352, seven arm joint positions and the gripper positions. It uses fixed camera calibration and the nominal Franka DROID robot XML for kinematics. The task loader and the audit code read benchmark data separately. The policy receives no episode index, target pose, object identifier, segmentation mask, reward or simulator state beyond the listed observations.

The online images include floating-point depth in metres from the simulator. The [depth video writer](https://github.com/allenai/molmospaces/blob/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3/molmo_spaces/utils/depth_utils.py#L542-L610) uses a 0.05–0.55 m encoding range. It can discard depths available to the controller, so the saved depth videos alone cannot reproduce the observations. These tests do not emulate the operating range of a physical depth sensor.

At 10 Hz, the adapter returns one absolute seven-joint command and one gripper command (0–255). Plans contain up to 24 actions. Feedback is used at the boundaries of planned segments. The adapter limits changes in arm targets to 0.158 radians per joint. The verifier allows 0.000002 radians of rounding error when reading the recorded commands. The controller keeps selected views, geometric hypotheses and retry state within the episode.

The rules were developed on separate public, in-domain development starts from the HardBench configurations, including overlapping houses and assets. Offline error analysis used simulator labels. These are benchmark-specific engineering results. The controller has no fitted weights. The results do not establish generalization to unseen homes, other robots or real hardware.

## Verify the package

Run this from the repository root with Python 3.11 or newer. The verification needs only the standard library.

```sh
python -I -B verify.py
```

The verifier checks the file manifest, source digests, CSV archive, one entry per trajectory and command-hash order. It recomputes category and overall success rates, equal-tailed 95% Beta intervals and joint jerk summaries from the episode records. You can also inspect the [file hashes](SHA256SUMS).

The original evaluator wrote one HDF5 batch per house. Each trajectory was checked against its initial configuration and command history, then checked again after transferring the compressed records. This package includes trajectory hashes and episode statistics. Running the simulation writes new HDF5 files and videos. Verifying the summaries alone cannot establish physical behavior.

## Run the simulation

The runs used Linux x86-64, CPython 3.11.15, MuJoCo 3.5.0, four CPU workers and one NVIDIA RTX 3080 Ti for headless EGL rendering. Use a fresh environment with EGL, an NVIDIA driver, FFmpeg and a working C compiler. The Linux input packages may also need the system's kernel development headers. Keep a writable filesystem for the extracted assets, videos and HDF5 files.

```sh
git clone https://github.com/allenai/molmospaces.git ../molmospaces
git -C ../molmospaces checkout --detach 4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
python -m pip install -r requirements-eval-linux.txt
python -m pip check
export NLTK_DATA="$PWD/../surveyarm-data/nltk_data"
python -m nltk.downloader -d "$NLTK_DATA" wordnet wordnet2022
```

The [evaluation dependencies](requirements-eval-linux.txt) omit one optional test utility from the [environment recorded for the original runs](requirements-linux.txt). The [Linux wheel for decord 0.6.0](https://pypi.org/project/decord/0.6.0/#files) advertises Python 3 but carries a CPython 3.6 tag inside. On Linux x86-64 with Python 3.11, pip 25.0.1 and 26.1.2 report an unsupported platform when checking that package. The pinned [upstream test helpers](https://github.com/allenai/molmospaces/blob/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3/molmo_spaces/utils/test_utils.py#L9) use it to read videos. The controllers, evaluator and CSV converter here do not require those helpers.

Pick one command per task and run them sequentially. Each results directory must be new. Use the device allocated to your process for EGL. The recorded runs used a single visible device.

```sh
python -I reproduce.py Close ../surveyarm-data --source ../molmospaces --download --run ../result-close
python -I reproduce.py Open ../surveyarm-data --source ../molmospaces --download --run ../result-open
```

The door tasks need 71 asset files (about 2.62 GB compressed) and one benchmark archive. `--download` permits fetching missing inputs from the project's public storage. Existing files are checked by size and SHA-256. Omit `--run` and its argument for an input and source check. Supply `--archives PATH` to reuse asset archives organized by their original storage keys. See the [upstream data terms](https://github.com/allenai/molmospaces/tree/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3#license) before downloading.

The limits in the unmodified task JSON are Close-v1 (300 actions, 30 s), Open-v1 (300 actions, 30 s). The [published thresholds](https://github.com/allenai/molmospaces/blob/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3/molmo_spaces/configs/base_open_task_configs.py#L20-L52) are 0.15 for Open and 0.85 for Close. Open counts a target reaching 15% of its joint travel. Close counts a target with at most 15% remaining open. Evaluation stops at the first crossing. Full extension or a latched closure is not required.

The driver verifies the upstream source tree at [`4d95e0c1efd9`](https://github.com/allenai/molmospaces/tree/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3) and materializes the recorded source set for each task. [runs.json](runs.json) maps each module to its exact file, including task-specific revisions. The loader uses the upstream local resource manager with pinned public archives. No scene assets are redistributed here.

The evaluator uses its default seed 42, requests depth through `force_enable_depth`, and keeps each house together with `episodes_per_batch=4096` to avoid the [repeated work-item behavior](https://github.com/allenai/molmospaces/issues/241). The original [CSV converter](https://github.com/allenai/molmospaces/blob/4d95e0c1efd9c827ac826c5ab5133c8663fcb1d3/scripts/benchmarks/eval_to_csv.py) runs with `--dt 0.1 --success-condition both`. Only the local path in the second CSV comment is replaced by the task name. Raw CSV digests are recorded separately. Small changes in rendering, contact or the numerical environment can change trajectories.

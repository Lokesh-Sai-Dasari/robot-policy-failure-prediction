# Can a learned robot policy tell when it is about to fail?

A robot that learned a task by copying human demonstrations will fail on some of its attempts. This project asks a simple question about those failures: **in the first couple of seconds of an attempt, before anything has visibly gone wrong, does the robot's own uncertainty already say that this attempt is going to fail?**

Built with AI pair-programming (Claude Code); I reviewed and ran it.

## Why it matters

A robot that fails silently is hard to trust. A robot that can say "I am not sure about this one" can stop and ask a person for help, hand the job to a safer fallback, or simply decline the attempt. That only works if the warning is real, meaning that the attempts it flags are in fact the ones that go wrong, and if the warning comes early enough to act on. This experiment measures both of those things on a small, fully reproducible task, and it compares the uncertainty signal against cheaper alternatives so that the result says something about uncertainty and not just about "any number computed from the rollout".

## The task and the data

The task is **PushT**: a round pusher has to shove a T-shaped block across a table until it covers a T-shaped target. The simulator scores every moment by how much of the target the block covers, and it counts an attempt as a success when coverage goes above 95% within 300 control steps (30 seconds at 10 Hz).

- **Demonstrations** come from the public Hugging Face dataset [`lerobot/pusht_keypoints`](https://huggingface.co/datasets/lerobot/pusht_keypoints), pinned to revision `ace8c161a68bc025c21a5f29f85b86a9a2c5e64b` (tag `v3.0`). It holds 206 episodes (25,650 frames) of a person teleoperating the pusher. Each frame gives the pusher position, eight keypoints on the block, and the action the person took, which is the position they told the pusher to move to. No images are used.
- **The simulator** is [`gym-pusht`](https://github.com/huggingface/gym-pusht) version 0.1.8, which runs the task with the pymunk 2D physics engine on the CPU.

Before training anything, the code replays every demonstration inside the simulator and checks that the simulator reproduces the recorded states. This guards against the classic silent bug of a dataset and a simulator disagreeing about coordinates or about what an action means. The replay also revealed something worth knowing up front: only a handful of the 206 human demonstrations cross the 95% line themselves. The demonstrations end with the block at roughly 86% to 97% coverage as this simulator scores it, so the 95% line is stricter than most of the examples the policy learns from. The exact figures from the run are printed at the top of `out/RESULTS.md`.

## The method

1. **Train five policies instead of one.** Each policy is a small neural network (a residual MLP) trained by behaviour cloning: it looks at the last two observations and predicts the next 16 pusher targets at once (an "action chunk"), of which the first 8 are executed before it plans again. The five policies have different random seeds and each one trains on its own bootstrap resample of the demonstration episodes, so each has seen a slightly different set of examples.
2. **Let one policy act while all five watch.** In each attempt one of the five drives the pusher. During the first T control steps, all five are asked what they would do from the current observation. Where they have all learned the same thing they agree; where the situation is unfamiliar they pull apart. The **ensemble disagreement** is the spread (variance) of their predicted actions, averaged over the early window and reported in pixels.
3. **Use only the early window.** Every warning signal is computed from the first **T = 20 steps (2 seconds)** or the first **T = 50 steps (5 seconds)** of a 30-second attempt. Nothing after step T is allowed into a signal; the rest of the attempt only decides the outcome. A unit test tampers with all the data after step T and checks that the signals do not change.
4. **Score the warning against what happened.** Each attempt is run to the end and labelled as a success or a failure, and then three things are measured (see "What is measured").

### Baselines

The disagreement signal is compared with signals that need no ensemble:

| Signal | What it is |
|---|---|
| Random score | A random number per attempt. Any useful signal has to beat this. |
| Action jerk (single model) | How sharply the acting policy's commands change from step to step. |
| Commanded step size (single model) | How far ahead of the pusher the acting policy's commands are. |
| Distance to training states (kNN) | How far the states the robot sees are from the nearest states in the demonstrations (mean distance to the 5 nearest). A standard "have I been here before?" check that needs the training data at run time but only one policy. |
| Low early progress (reference only) | One minus the best coverage reached so far. This reads the simulator's own score, which a real robot would not have for free, so it is shown as a reference point and not as a competitor. |

### What is measured

1. **Failure prediction.** AUROC of each signal for predicting that the attempt ends in failure, with 95% bootstrap confidence intervals over rollouts. AUROC is the chance that a randomly picked failed attempt had a higher warning score than a randomly picked successful one; 0.5 is a coin flip.
2. **Selective execution.** If the robot refuses the 20% or the 50% of attempts it is least sure about, what is the success rate on the attempts it keeps? The full curve is plotted too.
3. **Stress test.** The same measurements under conditions the demonstrations did not cover: Gaussian noise added to everything the policy observes (4, 8 and 16 pixels standard deviation in a 512-pixel workspace), and the block starting 20, 40 and 60 pixels outside the box of start positions used for the demonstrations. The questions are whether disagreement rises when the robot is out of its depth, and whether it still separates failures from successes there.

The plain success rate of the policy is reported as it comes out, whatever it is.

### How "failure" is defined

The default is the task's own criterion: an attempt fails if coverage never goes above 95%. A ranking metric such as AUROC stops meaning much when one outcome is very rare, and the demonstrations themselves rarely reach 95%, so the code contains a rule that was fixed before any full run:

- If more than 90% of ordinary attempts fail the 95% criterion, the threshold is lowered along a fixed ladder and the highest rung is used at which failures make up between 10% and 90% of attempts. The first rung is the **human level**: the coverage that 95% of the human demonstrations reach when replayed in the simulator. "Failure" then means "did not do as well as the people it learned from". The remaining rungs are 0.8, 0.7, down to 0.1.
- Whichever threshold is used is printed in the console output, stored in `out/metrics.json` and stated in `out/RESULTS.md`, together with the success rate under the task's own 95% criterion.
- A sensitivity table reports AUROC at several other thresholds, and a rank correlation with the coverage score that uses no threshold at all, so the conclusion can be checked against the choice.

## How to run

Python 3.12. On Linux, the pinned `torch` installs with CUDA support from PyPI.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                            # unit tests, well under a minute
python run.py --smoke                # tiny end-to-end pass, about a minute on a laptop CPU
python run.py --full                 # the real experiment
```

- `--smoke` trains two small policies for 400 steps on 40 demonstrations and runs 168 rollouts. It exists to prove that every stage runs. **Its numbers are not results**, and its output files say so.
- `--full` trains the five policies for 50,000 steps each on all 206 demonstrations, then runs 22,000 rollouts: 10,000 ordinary ones (2,000 with each policy acting) and 2,000 for each of the six stress conditions. The data is downloaded at run time (about 2 MB). Training uses a GPU if one is present; the rollouts are CPU physics and are spread over one process per available core. Expect roughly half an hour on a 24-core machine with one GPU (an estimate until the first full run is timed), and well under 2 GB of GPU memory.
- No display is needed. The code sets a dummy SDL video driver before the simulator is imported.
- Useful options: `--workers N` (rollout processes), `--device cpu`, `--seed N`, `--out-dir DIR`.

Outputs land in `out/`:

| File | Content |
|---|---|
| `metrics.json` | Every reported number, with the configuration, seeds, counts, timing, hardware and package versions |
| `RESULTS.md` | The same numbers as readable tables (generated from `metrics.json`, never typed by hand) |
| `fig_auroc.png`, `fig_selective.png`, `fig_stress.png`, `fig_coverage.png` | Figures |
| `rollouts.csv`, `rollouts.npz` | One row per rollout: outcome and every signal; and the raw early-window recordings |

Runs are seeded: the same seed gives the same resamples of the demonstrations, the same start states and the same noise. Physics and CPU inference repeat exactly on a given machine (two smoke runs on the same machine produce identical metrics; the coverage score is rounded to 12 decimals because the simulator's area computation varies in the last bit). GPU training is seeded but not guaranteed bit-identical across different hardware or library versions, so numbers can move slightly between machines.

### Continuous integration

`ci/github-actions.yml` runs the tests and the smoke pass on every push. It is stored outside `.github/workflows/` so that it does not run by default; copy it to `.github/workflows/ci.yml` to enable it.

## Results

One full run (`python run.py --full --device cpu`, 22 December 2026, a 32-core CPU node, 94.9 minutes, 22,000 simulated attempts). The complete tables are in [`RESULTS.md`](RESULTS.md).

**The short answer: the policy's own uncertainty gives a real but weak early warning, and a simpler check does better.**

The policy solved the task in 59.1% of 10,000 ordinary attempts. The table shows how well each signal, computed from the start of an attempt only, predicts that the attempt will fail (AUROC with 95% intervals; 0.5 is a coin flip).

| Signal | First 2 seconds | First 5 seconds |
|---|---|---|
| Ensemble disagreement (the method) | 0.564 [0.553, 0.576] | 0.602 [0.591, 0.613] |
| Distance to training states (kNN) | 0.580 [0.568, 0.591] | 0.634 [0.623, 0.646] |
| Action jerk (single model) | 0.564 [0.553, 0.575] | 0.614 [0.603, 0.625] |
| Commanded step size (single model) | 0.476 [0.464, 0.487] | 0.444 [0.433, 0.455] |
| Random score | 0.499 [0.487, 0.510] | 0.507 [0.496, 0.519] |

- **Disagreement beats chance, but not the baselines.** It is clearly above the random score, yet the distance to the training states is ahead of it by 0.032 from the first 5 seconds (interval 0.020 to 0.044). The jerkiness of one policy's commands is slightly ahead too. Training five policies did not buy a better warning than checking how familiar the current state is.
- **Refusing uncertain attempts helps a little.** Refusing the half of attempts with the highest disagreement raised the success rate on the rest from 59.1% to 66.1%. The kNN distance reached 68.3%.
- **Under unfamiliar conditions, disagreement rises but lags.** It grew by 26% with 16-pixel observation noise and by 19% when the block started 60 pixels outside the demonstrated area. The kNN distance separated those shifted starts from ordinary ones far better (AUROC 0.952 against 0.641).
- **Near-misses are the hard part.** The policy's median best coverage was 0.952, right on the 95% success line, so many failures look almost the same as successes. When failure means "best coverage below 0.9", the AUROC rises to 0.708 for disagreement and 0.779 for the kNN distance.

The figures and `out/metrics.json` are written by the run and are not committed.

## Limitations

- **One simple task, in simulation.** PushT is a 2D pushing task with exact, noise-free state observations. Nothing here shows that the same signal works on a real robot, with cameras, or on a harder task.
- **A plain policy.** The policies are small MLPs trained with a simple regression loss. Human demonstrations of this task are multi-modal (the block can be approached from either side), which this kind of policy handles poorly, so its success rate is expected to be well below the best published methods. The question here is about predicting its failures, not about maximising its success.
- **The confidence intervals are over rollouts only.** They say how much the numbers would move with a different set of start states. They do not include what would change if the five policies were retrained with different seeds; that would need several independent ensembles.
- **Five times the compute.** An ensemble costs five networks at training time and five forward passes per step while it is monitoring. Cheaper approximations were not tried.
- **Disagreement includes the acting policy.** The acting policy is one of the five whose spread is measured, which is the natural setup for an ensemble but means the signal is not fully independent of the actor.
- **The failure label may not be the task's own.** If the fallback rule above is triggered, "failure" means falling short of a coverage threshold below 95%. This is stated wherever a number is reported, and the sensitivity table shows how much the choice matters.
- **Stress conditions are synthetic.** Added Gaussian noise and shifted starts are stand-ins for real distribution shift, chosen because their strength can be dialled.
- **No tuning against the evaluation.** The hyperparameters were set before the full run and are not adjusted to make its results look better. The flip side is that the policy is probably not as good as it could be.

## Repository layout

```
run.py                  entry point (--smoke / --full)
failpred/config.py      all settings for both modes; dataset id and pinned revision
failpred/data.py        download and load the demonstrations, cut training windows
failpred/replay.py      replay the demonstrations in the simulator (data/simulator check)
failpred/policy.py      the policy network and ensemble training
failpred/env.py         simulator helpers, shifted start states
failpred/rollout.py     one rollout, and the process pool that runs thousands
failpred/signals.py     the warning signals, from the first T steps only
failpred/metrics.py     AUROC, bootstrap intervals, selective execution, failure rule
failpred/analysis.py    turns rollouts into the numbers in metrics.json
failpred/report.py      RESULTS.md and the figures
tests/                  unit tests
ci/github-actions.yml   CI definition (see above)
```

## Sources

- **Dataset:** `lerobot/pusht_keypoints`, Hugging Face Hub, Apache-2.0 licence, <https://huggingface.co/datasets/lerobot/pusht_keypoints>. It is a keypoint-observation version of the PushT demonstrations released with: C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", Robotics: Science and Systems (RSS), 2023.
- **Task:** the T-pushing task was introduced in: P. Florence, C. Lynch, A. Zeng, O. Ramirez, A. Wahid, L. Downs, A. Wong, J. Lee, I. Mordatch, J. Tompson, "Implicit Behavioral Cloning", Conference on Robot Learning (CoRL), 2021.
- **Simulator:** `gym-pusht` 0.1.8, Apache-2.0 licence, <https://github.com/huggingface/gym-pusht>, part of the LeRobot project: R. Cadene et al., "LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch", 2024, <https://github.com/huggingface/lerobot>. Physics by pymunk, <https://www.pymunk.org>.
- **Ensembles for uncertainty:** B. Lakshminarayanan, A. Pritzel, C. Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", NeurIPS, 2017.
- **Action chunking:** T. Zhao, V. Kumar, S. Levine, C. Finn, "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware", RSS, 2023.
- **Selective prediction and risk-coverage curves:** Y. Geifman, R. El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS, 2017.

## Licence

MIT, see `LICENSE`. The dataset and the simulator keep their own licences (both Apache-2.0).

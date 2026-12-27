# Maniverse_Rollout (Decoupled Agent Harness Policy)

**Contributor:** WeDojo / Maniverse | **Original code:** Decoupled from `wedojo/src/Maniverse_Rollout`

`Maniverse_Rollout` packages the simulator-free autonomous rollout **harness** (`contracts`, `runner`, `policies`, `runtime`, `postmortem`, and `skills`) as an XPolicyLab policy, while keeping all simulator-bound privileged tool adapters (`RoboDojo`, `CollisionWorld`, `SceneTools`, `ContactHistory`, `TabletopGuard`, `Recorder`) inside `wedojo/src/Maniverse_Rollout/adapters/`.

Shared conventions, split-machine deployment, and data formats follow the [XPolicyLab README](../../README.md). Official benchmark results are tracked on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Architecture

```text
XPolicyLab/policy/Maniverse_Rollout/        # Simulator-free Harness & Policy (ZERO Env.*/pxr/omni/newton imports)
├── harness/
│   ├── contracts.py                        # Environment Protocol, Tool/Observation/StepResult/Feedback/Exceptions
│   ├── config.py / artifacts.py            # Policy & rollout job validation, atomic JSON/hash helpers
│   ├── runner.py                           # Episode loop, submit_trajectory, checkpoint review, recovery queue
│   ├── postmortem.py                       # Sealed failure review & retry campaign orchestration
│   ├── policies/                           # anthropic (Qwen/Anthropic), antigravity (agy CLI), remote (WS), mock, prompts
│   └── runtime/                            # action_receipt, progress, query_context, recovery, skills, skill_updates, trajectory, transfer_budget
├── skills/ & AGENTS.md                     # Operating notes & skill update instructions
├── model.py                                # XPolicyLab Model(ModelTemplate) + WS RPC harness server
├── deploy.py                               # Unmodified Maniverse_Eval bridge (debug passthrough + EvalEnvHarnessAdapter)
└── deploy.yml / eval.sh / setup_eval_*.sh

wedojo/src/Maniverse_Rollout/               # Simulator Environment & Privileged Tool Host
├── adapters/                               # RoboDojo, CollisionWorld, SceneTools, ContactHistory, TabletopGuard, Recorder
├── cli.py / detached.py / replay.py        # Native rollout supervisor, Isaac SimulationPool, exact replay/resume
└── _harness.py + compat shims              # Loads harness from XPolicyLab/policy/Maniverse_Rollout/harness
```

## Installation

Eval-only / agent-harness policy (no training stage). The policy server environment only needs standard Python dependencies (`pyyaml`, `jsonschema`, `numpy`, `scipy`, and XPolicyLab's websocket server dependencies).

## Data Processing

Not applicable (eval-only / autonomous rollout agent policy).

## Training

Not applicable (eval-only / autonomous rollout agent policy).

## Evaluation

### 1. Debug closed-loop check (no simulator required)

```bash
cd XPolicyLab/policy/Maniverse_Rollout
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 <policy_env> base
```

### 2. Unmodified `Maniverse_Eval` evaluation (over XPolicyLab WebSocket)

```bash
cd XPolicyLab/policy/Maniverse_Rollout
export WEDOJO_QWEN_KEY="<your-key>"
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

### 3. Full privileged simulation rollout & datagen (via `wedojo`)

All privileged simulation tools (`inspect_contacts`, `inspect_depth`, `fit_functional_feature`, `propose_grasp`, `propose_placement`, `propose_handover`, `preview_motion`, `TabletopGuard`, HDF5/MP4/layout recording, replay, resume, postmortem) remain hosted in `wedojo/src/Maniverse_Rollout/adapters/` and invoke this harness automatically through:

```bash
cd /path/to/wedojo
# If XPolicyLab lives outside wedojo/, bind both checkouts once:
bash scripts/adapt_xpolicylab.sh /path/to/XPolicyLab
bash scripts/rollout.sh "Complete the task"
```

When `XPolicyLab` is placed outside `wedojo/`, `adapt_xpolicylab.sh` writes `wedojo/env_cfg/rollout/xpolicylab.json` and `XPolicyLab/policy/Maniverse_Rollout/wedojo_link.json` so both `wedojo` rollout workers and `XPolicyLab/policy/Maniverse_Rollout/eval.sh` locate each other automatically (you can also override dynamically with `XPOLICYLAB_ROOT` / `WEDOJO_ROOT` / `BENCH_ROOT` / `WEDOJO_KEY_FILE`).

## Configuration

Extra `deploy.yml` keys controlling the harness policy server:
- Choose `qwen`, `anthropic_compatible`, `antigravity_cli` or `openai_responses_ws` for `provider`. The Responses client accepts a WSS or HTTPS endpoint and reads `OPENAI_API_KEY` by default.
- `model`, `base_url`, `api_key_env`, `prompt_caching`
- `agy_bin`, `agy_sandbox`, `agy_effort`, `agy_persistent`, `agy_checkpoint_mode`
- `memory`, `mock_policy`, `max_ticks`, `max_api_calls`, `wall_seconds`, `request_seconds`, `skills_directory`, `run_root`
- `harness_mode`: `auto` (default: harness bridge in sim, passthrough in debug) | `passthrough`

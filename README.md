<p align="center"><img src="assets/reins_logo.png" alt="Reins" width="420"></p>

<h1 align="center">Reins: Agentic Autonomous Driving</h1>

<p align="center">
  Ellington Kirby<sup>1*</sup> · Elias Ramzi<sup>1*</sup> · Éloi Zablocki<sup>1</sup> · Monika Wysoczańska<sup>1</sup><br>
  Amaia Cardiel<sup>1,2</sup> · Andrei Bursuc<sup>1</sup> · Alexandre Boulch<sup>1</sup><br>
  <sup>1</sup>valeo.ai, Paris, France · <sup>2</sup>APTIKAL, LIG, Université Grenoble Alpes, France<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <b>Hand the reins to a frontier agent. It drives.</b><br>
  <a href="https://valeoai.github.io/Reins/">Project page</a> ·
  <a href="https://arxiv.org/abs/2612.22840">Paper</a> ·
  <a href="AGENTS.md">Set up (for your coding agent)</a> ·
  <a href="docs/USAGE.md">Docs</a> ·
  <a href="#citation">Citation</a>
</p>

Frontier agents write software and prove theorems. Can they drive a car?

**Reins** puts Claude Code, Codex or Antigravity, used as they are, in the driver's seat of
CARLA, on the standard closed-loop benchmarks, without fine-tuning. The
agent sees the cameras, writes its own code to measure the scene, and tells the car where to
go and for how long.

<p align="center"><img src="assets/hippo.png" alt="GPT-6.2 Sol stops for a hippo crossing the road on Fail2Drive" width="100%"></p>
<p align="center"><sub>GPT-6.2 Sol meets a hippo on a Fail2Drive generalization route. It brakes, waits until the whole animal has cleared the lane, and goes on. In its own words.</sub></p>

## Frontier agents drive competitively

| Bench2Drive, 220 routes | Driving score | Success rate |
|---|---:|---:|
| **Reins + Gemini 4 Neon** | **94.52** | **83.18** |
| Reins + GPT-6.2 Sol | 87.10 | 69.55 |
| Reins + Claude Opus 5.5 | 82.94 | 56.36 |
| MCL-VLA (best driving VLA) | 92.59 | 80.76 |
| TransFuser v6, camera only | 91.60 | – |

Gemini 4 Neon with Reins sets a new state of the art among camera-only methods.

## And it holds up on generalization

| Fail2Drive, harmonic mean | In distribution | Generalization | Change |
|---|---:|---:|---:|
| **Reins + Gemini 4 Neon** | 88.2 | **89.4** | **+1.4%** |
| BridgeDrive (LiDAR) | 93.3 | 78.3 | −16.0% |
| TransFuser v6 (LiDAR) | 91.7 | 74.8 | −18.4% |
| Reins + Claude Opus 5.5 | 76.5 | 73.3 | −4.2% |
| Reins + GPT-6.2 Sol | 79.2 | 72.3 | −8.8% |
| MCL-VLA (best VLA) | 84.7 | 72.3 | −14.6% |

Fail2Drive pairs every scenario with a shifted, long-tail twin. Every driving model trained on CARLA
loses ground on the twins. Gemini with Reins improves, and sets a new state of the art ahead of every
method that drives from sensors, LiDAR included. Opus and Sol lose 4.2% and 8.8%,
against about 15% for the best VLA. Only PDM-Lite, a rule-based expert that reads the simulator's ground truth, scores higher.

## How it works

<p align="center"><img src="assets/how_it_works.png" alt="Overview of Reins: the sensors, the agent and its tools, and the plan it commits to" width="100%"></p>

The simulator **pauses** while the agent thinks. The agent looks at the cameras, calls
perception tools, and writes Python to turn pixels into distances. Then it commits to a short
plan, and a low-level controller drives it for as long as the agent chose. Then the world
pauses again.

The method is deliberately simple. It is one prompt, one operator guide and one tool server,
the same for every agent family.

## What we learned

- **Reasoning is not the bottleneck.** Given the simulator's ground truth, every frontier
  agent drives our development routes almost perfectly.
- **An agent must know its body.** Without a plain-text explanation of how the car executes a
  plan, the driving score halves, even with perfect perception. Three lines of it recover
  most of the loss.
- **Agents build the tools they lack.** With a code sandbox, they write their own object
  finders, zooms and range estimates, route after route.

## Try it

Tell your coding agent:

> Set up https://github.com/valeoai/Reins

It will follow [`AGENTS.md`](AGENTS.md): install CARLA and the benchmark, check everything
without spending tokens, drive a route with every agent you have logged in, and report back.
You need Linux, an NVIDIA GPU and ~40 GB of disk.

## Documentation

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | the setup procedure, step by step with checks, written for coding agents (and people) |
| [`docs/USAGE.md`](docs/USAGE.md) | commands, configurations, agent families, rules for comparable results, licenses |
| [`docs/ALPASIM.md`](docs/ALPASIM.md) | driving reconstructed real-world AlpaSim scenes with FlexFuser |
| [`docs/HPC.md`](docs/HPC.md) | running CARLA or AlpaSim in a SLURM job on an HPC cluster while the agent stays local |
| [`docs/OPEN_MODELS.md`](docs/OPEN_MODELS.md) | driving with an open-weights model (Qwen3.8-27B) served locally with vLLM |
| [`docs/ADDING_AN_AGENT.md`](docs/ADDING_AN_AGENT.md) | support another agent CLI with one small adapter |
| [`prompts/`](prompts) | exactly what the driving agent reads: the driving loop, the operator guide, the protocol |

## Citation

```bibtex
@article{kirby2026reins,
  title   = {Reins: Agentic Autonomous Driving},
  author  = {Kirby, Ellington and Ramzi, Elias and Zablocki, {\'E}loi and Wysocza{\'n}ska, Monika and
             Cardiel, Amaia and Bursuc, Andrei and Boulch, Alexandre},
  journal = {arXiv preprint arXiv:2612.22840},
  year    = {2026}
}
```

Reins is released under the [MIT License](LICENSE). Setup fetches CARLA, Bench2Drive, Depth Pro 2,
SAM 3 and LEAD under their own licenses. See [`docs/USAGE.md`](docs/USAGE.md#licenses-of-what-setup-fetches).

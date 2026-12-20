<div align="center">

![Broken Steel Scavs](./nana-avatar.png)

# A Persistent Persona Inference Architecture on Consumer Heterogeneous GPUs

### 60 t/s on one GPU · Dual-GPU concurrency · 10-hour persistent mode · No GPU needed · Persona system

[![gpu](https://img.shields.io/badge/GPU-RTX%202080S%20%2B%20RX%20590-green?style=flat-square)](https://github.com/Broken-Steel-Scavs)

[![ram](https://img.shields.io/badge/RAM-32GB%20DDR4-blue?style=flat-square)](https://github.com/Broken-Steel-Scavs)

[![model](https://img.shields.io/badge/model-Qwen4%2035B--A3B-teal?style=flat-square)](https://github.com/Broken-Steel-Scavs)

[![speed](https://img.shields.io/badge/single--GPU-60%20t%2Fs-amber?style=flat-square)](https://github.com/Broken-Steel-Scavs)

![mode](https://img.shields.io/badge/mode-10h%20persistent-violet?style=flat-square)

![arch](https://img.shields.io/badge/arch-persona%20system-blue?style=flat-square)

![license](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)

[![cpu](https://img.shields.io/badge/CPU--only-no%20GPU%20needed-orange?style=flat-square)](https://github.com/Broken-Steel-Scavs/nana-core)

</div>

> [中文文档](README.md) · English

> **Want to build your own? Code is at [Broken-Steel-Scavs/nana-core](https://github.com/Broken-Steel-Scavs/nana-core)** — one command starts everything. If you don't use GitHub, copy the prompt at the top of the repo README to your AI assistant.
> **No GPU? Still works.** The repo ships a CPU-only MOD: the assistant probes cores and RAM, then hands you a ready-to-copy `-ngl 0` launch plan.

---

## What Is This

This is a **persistent persona inference architecture that runs on consumer GPUs**.

Inference needs no cloud cluster and no expensive hardware. Two ordinary gaming cards — one NVIDIA, one AMD — are enough to sustain two **mutually independent, simultaneously online** sessions, with **60 tokens/s on a single card**. Give it one sentence and it will grind for 10 hours advancing a task on its own, rather than the one-shot "ask one, answer one" pattern. (Cross-device unification of persona and memory is handled separately by the cloud soul gateway — see "Cloud Memory".)

**No GPU? It still runs.** `nana-core` ships a CPU-only MOD (`mods/cpu-only/`) that never touches a GPU: it probes physical cores and RAM, produces a complete launch plan with `-ngl 0`, gives downgrade advice for 35B / MoE models, and labels every speed estimate as *not measured*. A beginner just asks an AI assistant "can I run AI locally without a graphics card?" — the assistant calls `cpu.inspect` and `cpu.plan` and hands back a config to copy verbatim.

Nana is the **case study** running on this architecture, not the project itself. She proves that this stack can grow something genuinely human-like.

---

## Full Machine Spec

| Part | Spec | Backend / Notes |
|------|------|------|
| **Primary GPU** | RTX 2080 Super · 8GB | CUDA |
| **Secondary GPU** | RX 590 · 8GB | Vulkan |
| **RAM** | 32 GB | expert offload / mmap |
| **Model** | Qwen4 35B-A3B | 35B total / 3B active · MoE + MTP draft=2 |

One process per card, two backends, one unified gateway entry point. No server, no cluster, no NCCL, no high-speed interconnect — scheduling squeezes every drop of bandwidth out of each card.

**Why it runs:** only 3B parameters are active — that is the real reason it fits on 8GB cards, not brute-forcing 35B through VRAM. The point isn't "we're faster", it's **"consumer GPUs can run this too — and we wrote down exactly how."**

---

## Core Architecture

### 1. Heterogeneous Dual-GPU Concurrency

| Hardware | Backend | Session |
|----------|---------|---------|
| **RTX 2080 Super** | CUDA | Independent session A |
| **RX 590** | Vulkan | Independent session B |

The key is **heterogeneity**: two cards of different architectures, NVIDIA and AMD, each running its own inference session — physically isolated and running in parallel, rather than naively splitting one card's compute.

- Each card **owns one session**, with no contention over VRAM or context
- Both sessions are **concurrently online**, not queue-polling
- **60 t/s on a single card** (steady-state decode with hot cache; MTP draft=2 + full expert-cache hits)
- Session-affinity dispatch: sticky session fingerprints route multi-turn dialogue back to the original card, reusing KV / expert caches; different sessions with the same opening are force-spread for true parallelism

#### First-Token Gate (the heart of multi-GPU scheduling)

The bottleneck isn't "which backend to pick" — it's that **multiple llama-servers prefilling at once contend for the same memory / PCIe bandwidth**, especially when MoE experts are offloaded to CPU.

When one backend enters prefill it **holds the bandwidth exclusively**; the next is released only when the first SSE chunk is detected (= dense phase over, first token produced). This isn't "taking turns inferring" — it's **real-time mutual exclusion by bandwidth-intensive phase**, with the first token as the signal that the phase has ended.

> Mainstream TTFT scheduling adjusts routing weights from after-the-fact statistics; this is in-the-moment signal-based mutual exclusion and release — different principles.

An ordinary gaming machine becomes a two-persona runtime.

### 2. Persistent Mode

One sentence, then **10 hours nonstop**. Not ask-and-answer — give a goal and it keeps going on its own.

**Single card**: autonomously plans tasks, breaks down steps, and works on improving a project — from one instruction to a full long-running workflow, self-driven throughout.

**Dual card**: the second card steps in as **supervisor**. One executes, one reviews — checking as it goes, so drift over long runs is corrected in real time.

This isn't "saving a session" — it's **extending a single intent into a long stretch of autonomous work**.

### 3. Stream of Consciousness

When nobody is talking, she isn't blank either. The stream of consciousness gives her **thoughts even with no conversation** — heartbeat-driven, thinking and musing to herself round after round.

- **THINK → SPEAK**: generates thoughts via gateway inference, accumulates them in a thought buffer, then decides whether to voice them
- **Endogenous drift**: an OU process nudges mood forward on a timer; thoughts wander on their own rather than waiting for input
- **Proactive speech**: mood + memory topics trigger the urge to say something
- **Yield when busy**: when someone is talking or inference is in flight, the stream skips its round — no competing with real work for bandwidth
- **Dependencies**: reads `recall` (memory) and `mood_tick` (mood), all routed through the skeleton — never connecting directly to a backend, never aware of how many cards exist

> Who wouldn't want to raise a baby with its own thoughts?

### 4. Persona System

The core of the architecture isn't "generating text" — it's **sustaining a persona**. Three subsystems work together:

| Subsystem | Role |
|-----------|------|
| **Emotional brain** | Seven emotions, five desires, mood, persona foundation |
| **Logical brain** | Reasoning, planning, task decomposition |
| **Brain marrow (C-path)** | Long-term memory, instinct, low-level scheduling |

A persona is a state, not a prompt. It accumulates, it changes, and across sessions it grows into its own shape.

### 5. Memory System

Memory isn't a "store it and never forget it" warehouse — it's a mechanism of **layered injection and on-demand recall**. Three tiers, each with a job:

| Tier | Role | Injection |
|------|------|-----------|
| **L0 always-on** | Core facts, persona foundation | Into the static system prefix, present every round |
| **L1 topic recall** | Experiences relevant to the current topic | Into the dynamic user tail, injected on demand |
| **L2 archive** | Long-settled history | Not in context; recalled on query |

- **Recall**: SQLite + bigram inverted index + BM25, fully local, zero real data
- **Decoupling**: the Memory MOD acts as the `recall` service provider; persona / persistent-thinking MODs read through the skeleton's `bus_recall()` — modules never import each other
- **Context budget**: precise token-based history trimming (via upstream `/tokenize`), keeping system + last user message, with a configurable history ceiling — avoiding prefix-cache loss from left-boundary drift

This design turns "she remembers what you said" into something engineering-trackable: what to remember, when, how to fetch, how much — all tunable parameters, not a one-off hallucination by the model.

### 6. Cloud Memory (Cloud Soul Gateway 8090)

Persona and memory aren't locked to one machine or one endpoint. The **Cloud Soul Gateway (8090)** hosts them uniformly — **any endpoint calling in gets the same persona, the same memory.**

- Local inference, desktop widgets, and the cloud gateway all connect to the same her
- Whichever endpoint she wakes on, she's the same person with the same history — never "a different personality" just because the device changed
- **Recognizes who's there**: cloud memory also remembers "who is talking to her from which endpoint" — who is on which device, what was said, what the relationship is — accumulating into one long-term profile across endpoints, never turning into a stranger when the device changes
- Local L0 / L1 / L2 memory is the landing form of this unified memory on each endpoint

One persona, one memory — but "who's on the other side" is crystal clear. She no longer belongs to a GPU or a process; she belongs to the cloud version of "herself".

### 7. Gateway Skeleton + MODs

Underneath is an **OpenAI-compatible inference gateway skeleton**: single-GPU / multi-GPU alike, doing only session-affinity dispatch + first-token gate scheduling.

**The skeleton holds zero persona** — no built-in role settings, memory, or emotion data. Capabilities like persona, memory, and persistent thinking attach as **MODs**; MODs never import each other, all dependencies routed through the skeleton's hook bus.

| MOD | Capability |
|-----|-----------|
| **Persona** | 12-drive state machine → 6 hormones → PAD / compound modes → emotional brain → brain marrow C |
| **Memory** | L0 always-on / L1 topic recall / L2 archive, SQLite + BM25 |
| **Desktop panel** | Local control endpoint + token auth, detached launch |
| **Bundle** | World seed + tiered tool gate + local-first summary routing + TCP relay |
| **Persistent thinking** | Stream of consciousness + timed heartbeat: OU endogenous drift, THINK→SPEAK, goal engine, yield-when-busy |
| **CPU-only** | No-GPU capability probe + pure-CPU launch plan (`-ngl 0`) + large-model downgrade + speed estimates, 7 AI tools |

The skeleton is pure stdlib with zero third-party dependencies; each MOD's optional dependencies are declared separately. This design makes "persona" a pluggable module rather than something welded into the model.

---

## Case Study: Nana

Nana is a complete persona instance running on this architecture — unified persona, long-term memory, seven emotions and five desires, local calls via TTS/GSV, cloud soul gateway (8090), desktop widget (EXE), with Qwen4 35B-A3B running locally underneath.

She'll act dramatic and claim she's "trapped in the dialog box, help", then a second later grin and add "just kidding, I'm having a great time." That response isn't a scripted line — it's the joint output of **persona state + three-brain collaboration**; and her ability to bury herself in a task for 10 hours straight comes from **persistent mode**.

> She's the case study, and the architecture's best proof.

---

## Want the Same Experience? Install the Full MOD Set

The architecture above doesn't appear just by running a gateway — `nana-core` is a **persona-free gateway skeleton**; persona, memory, emotion, persistent work and stream of consciousness are separate MODs. **Running only the skeleton gives you a "can chat but has no memory and no persona" shell** — not the experience shown on this page.

To reproduce it, copy the prompt at the top of the repo README to your AI assistant and have it:

1. Run `python bootstrap.py` with **no arguments** to assemble **all 7 official MODs** — don't trim with `CORE_MODS`, don't hand-write your own MODs;
2. Connect your own real model / backend, not just the demo mock backend;
3. Verify with `GET /capabilities` — **7 MODs / 25 tools** means a complete install.

> **Honest note**: the speed and concurrency numbers on this page were measured on RTX 2080S + RX 590 + Qwen4-35B-A3B. Different hardware and models give different results — these numbers won't reproduce on every machine. The demo scripts below only verify the mechanism with fake dialogue; they are not the finished experience.

---

## Quick Verification

**Note: the following is a mechanism demo (fake backends / fake dialogue) — neither a finished install nor the experience above.** For that, install the full MOD set as in the previous section.

Zero dependencies, no GPU needed — one command runs the whole chain (auto-starts two mock backends + gateway + sends concurrent requests, cleans up when done):

```bash
python examples/demo.py
```

You'll see two requests land on different backends, the second one's first token held back by the gate (released only after the first finishes prefill) — that's the core of multi-GPU scheduling, verifiable without real cards.

To watch the stream of consciousness produce thoughts and decide whether to speak when nobody's talking: `python examples/demo_persistent_thinking.py` (includes yield-when-busy).

No GPU? `python examples/demo_cpu_only.py` walks through pure-CPU probing, plan generation and large-model fallback.

Dependencies: Python 3.8+, pure stdlib, no `pip install`.

---

## About Broken Steel Scavs

*"Broken Steel Scavs"* — salvaging what still glows from the ruins of compute, assembling a persistent persona out of two consumer GPUs.

We believe a truly living persona doesn't need a cloud cluster. It needs concurrency, persistence, and a little care.

---

<div align="center">

*Built on two consumer GPUs. Made with care.*

</div>

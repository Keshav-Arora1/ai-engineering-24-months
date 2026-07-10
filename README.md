# 🧠 AI Engineering: From First Principles to Research Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](CONTRIBUTING.md)

> *"The people who are crazy enough to think they can change the world are the ones who do."*

**A self-directed, 24-month curriculum to become a systems-level AI Research Engineer — built entirely from scratch.**

This repository documents my complete journey from programming fundamentals through custom GPU kernel authoring, distributed training infrastructure, reinforcement learning from human feedback, and production voice AI systems. Every algorithm is implemented from first principles. Every concept is backed by runnable code.

---

## 🎯 Mission

Prepare for research engineering roles at frontier AI laboratories by building **deep, verifiable understanding** of the entire modern AI stack — not through courses and certificates, but through **from-scratch implementations, paper reproductions, and open-source contributions**.

### Target Domains
- **Voice & Audio AI** — Voice Activity Detection, ASR, TTS (Sarvam AI focus)
- **Large Language Models** — Pre-training, fine-tuning, RLHF/GRPO, inference optimization
- **Distributed Systems** — Megatron-LM parallelism, DeepSpeed, custom CUDA/Triton kernels
- **Agentic AI** — Tool-calling agents, multi-agent orchestration, search-based reasoning (MCTS)

---

## 📂 Repository Structure

```
kesha_Soul_Action/                     # The main curriculum
│
├── py_king_part_1/                    # Core Python (CPython internals, OOP, FP)
├── py_king_part_2/                    # Advanced Python (async, GC, profiling, patterns)
├── py_king_part_3/                    # Linear Algebra (SVD, PCA, eigendecomposition)
├── py_king_part_4/                    # Calculus & Optimization (autograd, backprop)
├── py_king_part_5/                    # Core DSA (trees, graphs, DP)
├── py_king_part_6/                    # Applied Algorithms (KMP, Huffman, A*)
├── py_king_part_7/                    # Supervised ML from Scratch
├── py_king_part_8/                    # Unsupervised ML + Production Pipelines
├── py_king_part_9/                    # Neural Networks from Scratch (NumPy only)
├── py_king_part_10/                   # CNNs, RNNs & PyTorch Mastery
├── py_king_part_11/                   # Transformers from the Ground Up
├── py_king_part_12/                   # LLMs in Practice (LoRA, RAG, quantization)
├── py_king_part_13/                   # ★ Speech & Audio AI — VAD Deep Dive ★
├── py_king_part_14/                   # Computer Vision & Multimodal AI
├── py_king_part_15/                   # Production ML Engineering & MLOps
├── py_king_part_16/                   # Agentic AI & Advanced Architectures
├── py_king_part_17/                   # Flagship Projects (Voice AI, RAG, Document AI)
├── py_king_part_18/                   # Portfolio & Open Source Strategy
├── py_king_part_19/                   # Interview Preparation & Job Search
│
├── resources/                         # Curated books, courses, communities
├── mindset/                           # Daily frameworks, failure recovery, schedules
│
src/                                   # Reference implementations
├── parallelism.py                     # Megatron-LM tensor parallelism (Row/Column splits)
├── rl_grpo.py                         # GRPO reinforcement learning trainer
└── mcts_search.py                     # Token-level Monte Carlo Tree Search
```

Each part contains:
- **Concept documents** (`.md`) — Deep technical explanations with math, diagrams, and CPython internals
- **Executable code** (`.py`) — Runnable from-scratch implementations, not library wrappers

---

## 🔬 What "From Scratch" Means Here

This repository is not a collection of tutorials or library calls. Every core algorithm is implemented by hand:

| What | How |
|------|-----|
| Neural network | Pure NumPy — forward prop, backprop, all gradients derived on paper first |
| Autograd engine | Custom `Value` class with computational graph and topological-sort backward pass |
| Transformer | Every component separate — attention, multi-head, RoPE, RMSNorm, BPE tokenizer |
| VAD system | From raw audio → MFCC extraction → LSTM classifier → streaming inference |
| Optimizer | SGD, Momentum, Adam — with running mean/variance state tracking |
| Data structures | Hash tables with open addressing, AVL trees with rotations, Dijkstra with heaps |

---

## 📊 Progress

> Updated as modules are completed.

| Phase | Status | Timeline |
|-------|--------|----------|
| Phase 0: Foundations (Python, Math, DSA) | 🔄 In Progress | Months 1-3 |
| Phase 1: Classical ML & Deep Learning | ⬚ Planned | Months 4-6 |
| Phase 2: Transformers, LLMs, Speech AI | ⬚ Planned | Months 7-12 |
| Phase 3: Flagship Projects & Job Prep | ⬚ Planned | Months 13-18+ |

---

## 🛠️ Technical Stack

- **Languages:** Python 3.10+, CUDA C++ (future), OpenAI Triton (future)
- **Core Libraries:** NumPy, PyTorch, Hugging Face Transformers
- **Infrastructure:** Docker, FastAPI, MLflow, Weights & Biases
- **Audio:** librosa, scipy.signal, custom DSP pipelines
- **Hardware:** NVIDIA GPUs (Colab/Paperspace for training runs)

---

## 🤝 Contributing

This is primarily a personal learning repository, but if you find errors, have suggestions, or want to collaborate on implementations, PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <i>Built with discipline, not motivation. One commit at a time.</i>
</p>

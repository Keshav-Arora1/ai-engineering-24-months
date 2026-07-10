# 🧪 The AGI Research Mad Scientist Roadmap: Cracked Mental Mode

> *"If you cannot construct it from raw primitives, derive its gradients by hand, write its custom CUDA kernels, and shard it across 1,024 GPUs, you do not understand it."*

Welcome to the definitive, high-density roadmap designed to take you from a standard developer to a top-tier **Research Scientist** or **Research Engineer** at frontier labs (OpenAI, Anthropic, Google DeepMind, Moonshot AI, MiniMax). This document outlines a rigorous, week-by-week curriculum over 18 months, covering mathematical theory, low-level GPU programming, distributed scale training, and search-based reinforcement learning.

---

## 🗺️ Core Pillars & Daily Execution Loop

To execute this roadmap successfully, you must commit to the **Daily Academic-Engineering Loop (10 hours/day)**:
*   **08:00 - 10:00 (Math & Theory):** Derivations on paper (first principles, gradients, optimization loops).
*   **10:00 - 14:00 (Systems & Kernels):** Coding custom CUDA/Triton kernels or distributed sharding pipelines.
*   **14:00 - 15:00 (Break & Review):** Read one landmark research paper.
*   **15:00 - 19:00 (Integration & Projects):** Integrating components into your flagship reasoning system.
*   **19:00 - 20:00 (Documentation & Blogging):** Writing down learnings to build your technical brand.

---

## 📈 PART 1: THE 18-MONTH CURRICULUM

```
[Phase 0: Math & Autograd] ──► [Phase 1: GPU Kernels] ──► [Phase 2: Scale Infra] ──► [Phase 3: RL & Reasoning] ──► [Phase 4: Capstone & Lab Prep]
```

---

### PHASE 0: MATHEMATICAL FOUNDATIONS & AUTOGRAD (Months 1-3)
*Goal: Master the mathematical mechanics of deep learning and build custom auto-differentiation engines.*

#### Month 1: Advanced Linear Algebra & Vector Calculus
*   **Week 1: Vector Spaces & Matrix Transformations**
    *   *Topics:* Linear independence, span, basis, null space, rank-nullity theorem, orthonormalization (Gram-Schmidt).
    *   *Derivations:* Derive Singular Value Decomposition (SVD) and Principal Component Analysis (PCA) from scratch.
    *   *Code:* Implement SVD image compression in pure NumPy.
*   **Week 2: Spectral Theory & Matrix Factorizations**
    *   *Topics:* Eigenvalues, eigenvectors, diagonalization, symmetric matrices, quadratic forms, Cholesky decomposition.
    *   *Derivations:* Derive QR decomposition and spectral theorem.
    *   *Code:* Build a QR decomposition solver in NumPy.
*   **Week 3: Multivariate Calculus & Differential Operators**
    *   *Topics:* Jacobians, Hessians, directional derivatives, Taylor series expansions for vector functions.
    *   *Derivations:* Compute the Hessian matrix of a multivariate Gaussian distribution.
    *   *Code:* Write a numerical gradient and Hessian checker in Python.
*   **Week 4: Information Theory Foundations**
    *   *Topics:* Entropy, cross-entropy, Kullback-Leibler (KL) divergence, Mutual Information, Jensen-Shannon divergence, Wasserstein distance.
    *   *Derivations:* Prove the non-negativity of KL divergence using Jensen's Inequality.
    *   *Code:* Implement discrete and continuous KL divergence estimators.

#### Month 2: Optimization Theory & Generalization
*   **Week 5: Convex Optimization**
    *   *Topics:* Convex sets, convex functions, local vs. global minima, Epigraphs, Subgradients.
    *   *Derivations:* Prove the convexity of the Log-Sum-Exp function.
    *   *Code:* Implement a convex optimization solver using subgradient descent.
*   **Week 6: Constrained Optimization & Duality**
    *   *Topics:* Lagrange multipliers, KKT (Karush-Kuhn-Tucker) conditions, primal and dual formulations, Slater's condition.
    *   *Derivations:* Derive the dual formulation of Support Vector Machines (SVM).
    *   *Code:* Write an SVM solver using quadratic programming.
*   **Week 7: First-Order Optimizers from First Principles**
    *   *Topics:* Stochastic Gradient Descent (SGD), Momentum, RMSProp, Adam, AdamW.
    *   *Derivations:* Derive the bias correction formulas used in the Adam optimizer.
    *   *Code:* Implement Adam and AdamW from scratch in PyTorch.
*   **Week 8: Generalization & Statistical Learning Theory**
    *   *Topics:* PAC learning, VC Dimension, Rademacher Complexity, Bias-Variance Trade-off, Double Descent curve, Neural Tangent Kernels (NTK).
    *   *Derivations:* Derive the generalization error bounds for a binary classifier.
    *   *Code:* Run a toy experiment demonstrating double descent in deep neural networks.

#### Month 3: Autograd Engines & Tensor Primitives
*   **Week 9: Scalar Autograd Engine (micrograd-level)**
    *   *Topics:* Computational Directed Acyclic Graphs (DAG), topological sorting, local gradients, reverse-pass accumulation.
    *   *Coding:* Build a complete scalar-level autograd engine (`Value` class) with forward/backward nodes for addition, subtraction, multiplication, power, division, exp, tanh, and ReLU.
*   **Week 10: Multi-dimensional Tensor Autograd**
    *   *Topics:* Tensor broadcasts, shape alignment, Jacobian-vector products (JVP), vector-Jacobian products (VJP).
    *   *Coding:* Extend your autograd engine to support N-dimensional tensors with automatic shape broadcasting in the backward pass.
*   **Week 11: Deriving Transformer Gradients by Hand**
    *   *Derivations:* Write out the complete backward pass gradients for:
        *   Softmax + Cross-Entropy Loss.
        *   Layer Normalization (LayerNorm).
        *   RMS Normalization (RMSNorm).
*   **Week 12: Verification and Testing**
    *   *Coding:* Implement unit tests verifying your custom tensor autograd engine's gradients against PyTorch's `autograd.gradcheck` using double precision (FP64).

---

### PHASE 1: HIGH-PERFORMANCE GPU KERNEL DEVELOPMENT (Months 4-6)
*Goal: Understand GPU hardware limitations and write custom kernels using CUDA C++ and OpenAI Triton.*

```
                 [ GPU Execution Mapping ]
   Grid of Blocks ──► Thread Block (maps to SM) ──► Warp of 32 Threads
                                                      (runs on Execution Units)
```

#### Month 4: GPU Hardware & CUDA C++ Basics
*   **Week 13: Hardware Execution Architecture**
    *   *Topics:* Streaming Multiprocessors (SMs), CUDA cores, Tensor Cores, Register Files, Warp Scheduler, latency hiding.
    *   *Concepts:* Understand the SIMT (Single Instruction, Multiple Threads) execution model.
    *   *Practical:* Run command-line utilities to query GPU specs (registers per SM, shared memory capacity per block).
*   **Week 14: CUDA Memory Hierarchy**
    *   *Topics:* Global Memory (HBM/DRAM) bandwidth, L2 Cache, L1/Shared Memory (SRAM), Registers.
    *   *Concepts:* Master memory coalescing (warp alignment rules). Understand the difference between memory-bound and compute-bound regimes using the Roofline model.
*   **Week 15: Vector Addition & Operator Fusion**
    *   *Triton:* Implement a vector addition kernel.
    *   *CUDA C++:* Implement the same kernel. Build a fused `Bias-GeLU` activation kernel. Benchmark HBM bandwidth compared to PyTorch non-fused implementations.
*   **Week 16: Shared Memory & Bank Conflicts**
    *   *Topics:* The 32 shared memory banks, bank conflict serialization (4-byte boundaries).
    *   *Coding:* Implement a 2D shared memory staging kernel. Resolve bank conflicts using column padding (stride allocation).

#### Month 5: Memory-Bound Deep Learning Kernels
*   **Week 17: Safe Softmax & Reduction**
    *   *Concepts:* Log-Sum-Exp subtraction trick for numerical stability.
    *   *Coding:* Implement Softmax in Triton and CUDA. Use warp shuffle primitives (`__shfl_down_sync`) to achieve fast reductions within warps.
*   **Week 18: Fused RMSNorm (Forward & Backward)**
    *   *Concepts:* Feature-dimension mean/variance reduction, local cache, saving activations for backward gradient calculation.
    *   *Coding:* Implement custom RMSNorm Forward and Backward kernels in Triton. Verify gradients.
*   **Week 19: Fused LayerNorm (Forward & Backward)**
    *   *Concepts:* Standard deviation normalization, scaling, shift.
    *   *Coding:* Implement custom LayerNorm Forward and Backward in Triton. Verify alignment with PyTorch's native implementation.
*   **Week 20: Fused Rotary Position Embeddings (RoPE)**
    *   *Concepts:* Complex numbers rotation, sin/cos coordinate transformation, feature dimension slicing.
    *   *Coding:* Write a fused RoPE kernel in Triton to rotate Query and Key states dynamically.

#### Month 6: Compute-Bound Kernels & FlashAttention
*   **Week 21: Tiled Matrix Multiplication (GEMM)**
    *   *Concepts:* Thread-cooperative loading, SRAM tiling, accumulator register reuse.
    *   *Coding:* Implement a tiled GEMM kernel in Triton. Validate performance across varying matrix sizes (M, N, K).
*   **Week 22: Advanced GEMM with Tensor Cores**
    *   *Concepts:* Mixed precision layouts (FP16/BF16/FP8), double buffering, asynchronous copies (`cp.async`).
    *   *Coding:* Target Tensor Cores using Triton's `tl.dot()`. Optimize block-tile sizes using `@triton.autotune`.
*   **Week 23: FlashAttention-2 (Forward Pass)**
    *   *Concepts:* Online softmax scaling updates, query-row work partitioning, keeping intermediate states in registers.
    *   *Coding:* Implement a FlashAttention-2 Forward pass kernel in Triton. Benchmark against standard scaled dot-product attention for sequences up to 64K.
*   **Week 24: FlashAttention-2 (Backward Pass)**
    *   *Concepts:* Gradient accumulation, online scaling factor propagation, intermediate local memory recomputation.
    *   *Coding:* Implement the FlashAttention-2 Backward pass in Triton. Verify gradient correctness.

---

### PHASE 2: LARGE-SCALE DISTRIBUTED INFRASTRUCTURE (Months 7-9)
*Goal: Scale training loops across clusters by partitioning parameters, gradients, sequence dimensions, and experts.*

```
                 [ 3D Parallelism Map ]
      ┌─────────────────────┴─────────────────────┐
      ▼                                           ▼
[ Tensor Parallelism ]                  [ Pipeline Parallelism ]
Column/Row Linear Splitting             GPipe / 1F1B Scheduling
(Within Single GPU Node)                (Across GPU Nodes)
```

#### Month 7: Tensor & Pipeline Parallelism
*   **Week 25: Column-Parallel Linear Layers**
    *   *Concepts:* Splitting weights vertically: $W = [W_1, W_2]$. Input broadcast, sharded outputs.
    *   *Coding:* Implement a custom PyTorch Distributed `ColumnParallelLinear` layer.
*   **Week 26: Row-Parallel Linear Layers**
    *   *Concepts:* Splitting weights horizontally. Input sharding, All-Reduce summation of output shards.
    *   *Coding:* Implement a custom PyTorch Distributed `RowParallelLinear` layer. Combine with `ColumnParallelLinear` to build a Megatron MLP block.
*   **Week 27: Pipeline Parallelism (GPipe vs. 1F1B)**
    *   *Concepts:* Sequential layer splitting, micro-batching, pipeline bubbles, bubble fraction math:
        $$F_{\text{bubble}} = \frac{p - 1}{m}$$
    *   *Coding:* Write a simulation of a 1F1B (One Forward, One Backward) scheduler using dummy networks across multiple process groups.
*   **Week 28: Interleaved 1F1B & PP Optimizations**
    *   *Concepts:* Non-contiguous layer blocks allocation to reduce bubble sizes, communication overlap.
    *   *Coding:* Implement an interleaved 1F1B scheduler. Trace and profile pipeline execution speed.

#### Month 8: Context Parallelism, MoE & ZeRO
*   **Week 29: Context Parallelism (CP)**
    *   *Concepts:* Sequence-dimension splitting, Ring Attention execution, overlapping communications.
    *   *Coding:* Write a Ring Attention simulator sharding the sequence dimension across 4 GPUs, passing Key/Value states in a circular ring.
*   **Week 30: Ulysses Context Parallelism**
    *   *Concepts:* Transposing sequence dimension to head dimension using All-to-All communication, local attention calculation per head.
    *   *Coding:* Implement the Ulysses communication transposition block in PyTorch.
*   **Week 31: Mixture of Experts (MoE) Routing**
    *   *Concepts:* Top-K gating networks, load balancing auxiliary loss, router z-loss calculation.
    *   *Coding:* Build a sparse MoE routing layer with load-balancing math.
*   **Week 32: ZeRO Memory Sharding (DeepSpeed/FSDP)**
    *   *Concepts:* ZeRO-1 (optimizer states), ZeRO-2 (gradients), ZeRO-3 (parameters).
    *   *Coding:* Implement a PyTorch custom FSDP-like wrapper that shards model parameters and gathers them on-demand via `All-Gather` during forward and backward passes.

#### Month 9: Profiling & Networking
*   **Week 33: NCCL Communication Collectives**
    *   *Concepts:* Ring vs. Tree network topologies, collective communications (`All-Reduce`, `All-Gather`, `Reduce-Scatter`, `All-to-All`).
    *   *Practical:* Build a benchmark script measuring the bandwidth of different NCCL collectives across multi-GPU setups.
*   **Week 34: CPU-GPU Synchronization & Overlap**
    *   *Concepts:* Non-blocking transfers, CUDA streams, CUDA Graphs to record and replay kernel launch groups, eliminating CPU launch latency.
    *   *Coding:* Implement a training loop utilizing multiple CUDA streams to overlap HBM memory copies with execution.
*   **Week 35: Profiling with Nsight Systems (`nsys`)**
    *   *Practical:* Run `nsys` to capture execution timelines. Find stream serialization bottlenecks and CPU-GPU synchronization stalls.
*   **Week 36: Profiling with Nsight Compute (`ncu`)**
    *   *Practical:* Run `ncu` on your custom kernels. Check speed-of-light metrics, occupancy constraints, and memory pipeline bottlenecks.

---

### PHASE 3: REINFORCEMENT LEARNING & REASONING ARCHITECTURES (Months 10-12)
*Goal: Build alignment algorithms, process reward models, and inference-time token search pipelines.*

#### Month 10: RLHF Foundations & PPO
*   **Week 37: The Actor-Critic Framework**
    *   *Concepts:* Policy network, Value network, Reference model, Reward model.
    *   *Math:* Derive policy gradient theorem and advantage estimation.
    *   *Coding:* Set up the 4-model initialization pipeline in PyTorch.
*   **Week 38: PPO (Proximal Policy Optimization)**
    *   *Concepts:* PPO clipped surrogate loss, value loss clipping, Generalized Advantage Estimation (GAE).
    *   *Coding:* Implement a PPO update loop.
*   **Week 39: KL Divergence Penalties**
    *   *Concepts:* Keeping the policy from drifting too far from the base model, dynamic KL coefficient adjustment.
    *   *Coding:* Implement dynamic KL penalty steps.
*   **Week 40: DPO (Direct Preference Optimization)**
    *   *Concepts:* Bypassing reward and critic models, preference log-ratio optimization.
    *   *Math:* Derive the DPO loss function from the Bradley-Terry preference model.
    *   *Coding:* Implement a complete DPO loss training step.

#### Month 11: Group Relative Policy Optimization (GRPO)
*   **Week 41: GRPO Architecture**
    *   *Concepts:* Critic-free RL, group sampling, relative advantage calculations.
    *   *Math:* Derive the GRPO surrogate loss and relative advantage formulation.
    *   *Coding:* Build a group sampler that generates $G=8$ completions per prompt.
*   **Week 42: Unbiased KL Estimation**
    *   *Concepts:* Schulman's $k_3$ estimator.
    *   *Coding:* Implement the $k_3$ KL estimator in your GRPO loss function.
*   **Week 43: Verifiable Reward Systems**
    *   *Concepts:* Rule-based correctness verification, code execution sandboxes, mathematical parser validation.
    *   *Coding:* Build a Python sandbox compiler executor that runs generated code against test cases and assigns rewards.
*   **Week 44: Reward Hacking Countermeasures**
    *   *Concepts:* Length optimization exploitation, formatting constraints validation.
    *   *Coding:* Add dynamic length penalties and strict XML structure rewards to prevent policy hacking.

#### Month 12: Inference-Time Compute & Token-Level Search
*   **Week 45: Monte Carlo Tree Search (MCTS) over Tokens**
    *   *Concepts:* Selection, Expansion, Simulation, Backpropagation in token space.
    *   *Coding:* Build the MCTS tree structure to manage token sequences.
*   **Week 46: PUCT Selection Function**
    *   *Concepts:* Exploring vs. exploiting using prior token probabilities:
        $$\text{PUCT}(s, a) = Q(s, a) + C_{\text{puct}} P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)}$$
    *   *Coding:* Implement the selection algorithm in your tree search.
*   **Week 47: Process Reward Models (PRM)**
    *   *Concepts:* Step-level verifiers, labeling intermediate steps, value estimation rollouts.
    *   *Coding:* Train a binary classifier step evaluator (PRM) to score intermediate reasoning blocks.
*   **Week 48: Reasoning Token Generation (o1/R1 Style)**
    *   *Concepts:* Structuring internal chain-of-thought inside `<thought> ... </thought>` tags, self-correction triggers.
    *   *Coding:* Build the inference pipeline that wraps MCTS token search around a base LLM to generate reasoned outputs.

---

### PHASE 4: AUDIO DOMAIN & CAPSTONE INTEGRATION (Months 13-15)
*Goal: Master Digital Signal Processing, speech modeling, and build a unified capstone project.*

#### Month 13: Digital Signal Processing (DSP) & VAD
*   **Week 49: Audio Signal Fundamentals**
    *   *Concepts:* Sampling theorem (Nyquist), quantization, waveform manipulation.
    *   *Coding:* Implement a raw PCM audio file reader and resampler.
*   **Week 50: Spectral Analysis**
    *   *Concepts:* Fast Fourier Transform (FFT), Mel scale conversion, Mel-Spectrogram generation, MFCCs.
    *   *Coding:* Build a Mel-Spectrogram feature extraction pipeline in PyTorch.
*   **Week 51: Voice Activity Detection (VAD) Primitives**
    *   *Concepts:* Root-Mean-Square (RMS) energy, Zero-Crossing Rate (ZCR), adaptive thresholding.
    *   *Coding:* Write an energy-based real-time streaming VAD from scratch.
*   **Week 52: Advanced VAD Models**
    *   *Concepts:* Silero VAD architecture, temporal feature extraction using LSTMs and CNNs.
    *   *Coding:* Train a small LSTM-based VAD on a noisy conversational speech dataset.

#### Month 14: Speech Recognition & Text-to-Speech
*   **Week 53: CTC Loss Derivation & Implementation**
    *   *Concepts:* Alignment-free sequence transduction, dynamic programming search.
    *   *Coding:* Implement the Connectionist Temporal Classification (CTC) loss forward pass.
*   **Week 54: Whisper Architecture**
    *   *Concepts:* Encoder-Decoder audio transformer, cross-attention alignment, multilingual tokens.
    *   *Practical:* Fine-tune a Whisper-small model on a custom low-resource language dataset.
*   **Week 55: Text-to-Speech (TTS) Architectures**
    *   *Concepts:* Non-autoregressive generation, durations prediction, VITS (Variational Inference with adversarial learning).
    *   *Practical:* Train a lightweight VITS model on a custom voice dataset.
*   **Week 56: Vocoders**
    *   *Concepts:* HiFi-GAN, neural synthesis from spectrograms.
    *   *Coding:* Implement a HiFi-GAN inference pipeline.

#### Month 15: Flagship Capstone Development
*   **Weeks 57-60: The End-to-End Reasoning Platform**
    *   *Objective:* Build a unified voice-enabled reasoning agent.
    *   *System Specifications:*
        *   **Frontend:** Real-time audio streamer with custom VAD.
        *   **Reasoning Core:** A local language model utilizing your custom MCTS step-level search pipeline guided by a custom-trained PRM.
        *   **Distributed Layer:** Sharded model execution using Megatron-LM tensor parallel linear layers.
        *   **Output:** TTS speech generation.
    *   *Deliverables:* A benchmark report, a video demonstration, and a public GitHub repository.

---

### PHASE 5: LAB SELECTION, DEFENSE & BRAND BUILDING (Months 16-18)
*Goal: Establish your industry presence, refine your resume, and prepare your technical presentations.*

#### Month 16: Open Source Contribution & Portfolios
*   **Week 61: Open Source Engineering**
    *   *Target:* Submit structural pull requests to major libraries (e.g. Hugging Face TRL, PyTorch Distributed, Unsloth).
*   **Week 62: Technical Writing**
    *   *Target:* Write 3 deep-dive blog posts with complete profiling data (using NCU/nsys) and custom kernel benchmarks.
*   **Week 63: Personal Website & Repository Optimization**
    *   *Target:* Polish your capstone's documentation. Create interactive diagrams showcasing memory layouts and tensor splits.
*   **Week 64: Community Engagement**
    *   *Target:* Present your capstone benchmarks to technical communities (e.g. CUDA Mode / GPU Mode).

#### Month 17: Interview Preparation & Derivation Practice
*   **Week 65: Whiteboard Math Drills**
    *   *Target:* Practice deriving Softmax, LayerNorm, RMSNorm, and attention gradients on a whiteboard under time pressure.
*   **Week 66: ML System Design Scenarios**
    *   *Target:* Practice design questions: "How would you design a training run for a 100B model on 512 GPUs with slow inter-node connectivity?"
*   **Week 67: LeetCode & Coding Drills**
    *   *Target:* Solve Blind 75 list, focusing on graph structures, tree traversals, and dynamic programming optimization.
*   **Week 68: Mock Technical Screenings**
    *   *Target:* Partner with peers to conduct mock interviews covering both ML theory and low-level code implementations.

#### Month 18: Lab Application & Defense Presentation
*   **Week 69: Target Lab Mapping**
    *   *Target:* Match your capstone and research to specific labs (MiniMax, Moonshot AI, OpenAI, Anthropic, DeepMind).
*   **Week 70: Creating the 3-Year Research Agenda**
    *   *Target:* Write a formal document outlining your research goals, expected bottlenecks, and plans to advance AGI.
*   **Week 71: The Defense Deck**
    *   *Target:* Build a slide deck explaining your capstone architecture, custom GPU kernels, profiling optimizations, and future agenda.
*   **Week 72: Execution**
    *   *Target:* Submit applications, present your defense deck, and tackle the hiring loops.

---

## 📄 Target Lab Directory & Profiles

1.  **OpenAI:** Focuses on massive scale, safety alignment (RLHF), and inference-time compute (o1/o3). High expectations for system scaling and mathematical foundations.
2.  **Anthropic:** Focuses on mechanistic interpretability, safety alignment (Constitutional AI), and core infrastructure. Expect questions on micro-autograd implementations and numerical stability.
3.  **Moonshot AI (Kimi):** Focuses on long-context operations and efficient serving architectures (Mooncake). Highly tests optimization of KV cache footprint, PageAttention, and distributed clusters.
4.  **MiniMax:** Focuses on consumer AI applications, voice, and robust post-training. Expect questions on VAD, speech-to-text modeling, and post-training reinforcement learning.

---

## ⚡ Reference Blueprint Codebases

The following reference implementations are provided inside the `src/` directory to serve as your code bases for this curriculum:
1.  **[parallelism.py](file:///home/user/my-app/src/parallelism.py):** Implements Megatron-LM style Column and Row Parallel linear layers using PyTorch distributed collectives.
2.  **[rl_grpo.py](file:///home/user/my-app/src/rl_grpo.py):** Implements a toy GRPO trainer incorporating group relative advantages and Schulman's KL estimator.
3.  **[mcts_search.py](file:///home/user/my-app/src/mcts_search.py):** Implements token-level Monte Carlo Tree Search using policy probabilities and value network score propagation.

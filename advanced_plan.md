# 🧪 The AGI Research Mad Scientist Roadmap: Cracked Mental Mode

> *"If you cannot construct it from raw primitives, derive its gradients by hand, and write its custom CUDA kernels, you do not understand it."*

This is an absolute, uncompromising curriculum designed to build the engineering and theoretical depth required to join frontier AI labs (OpenAI, Anthropic, Google DeepMind, Moonshot AI, MiniMax) as a **Research Scientist** or **Research Engineer**.

---

## 🗺️ Core Pillars of the Cracked Researcher

```mermaid
mindmap
  root((AGI Research Scientist))
    Hardware Engineering
      CUDA C++ & Triton
      SRAM/HBM Tiling
      Roofline Analysis
    Distributed Systems
      3D Parallelism
      NCCL Collectives
      Ring Attention / CP
    Post-Training & RL
      GRPO Loops
      Dynamic KL Constraints
      Reward Hacking Defenses
    Reasoning & Search
      MCTS Inference Pipelines
      PUCT Selection
      PRM/ORM Fusion
```

---

## 1. Low-Level GPU Kernel Engineering (CUDA & OpenAI Triton)

To compete with top researchers, you must master the hardware execution paths. Standard PyTorch execution is memory-bound due to frequent HBM roundtrips. You will learn to fuse operations to maximize arithmetic intensity.

### 1.1 The Hardware Execution Syllabus
*   **SIMT & Warps:** Master warp-level programming. Understand warp divergence (execution serialization) and learn to align branching boundaries to warp limits (32 threads).
*   **Memory Optimization:**
    *   **Global Memory (HBM):** Master coalesced memory access patterns (contiguous, aligned loads/stores per warp).
    *   **Shared Memory (SRAM):** Manage SRAM allocations. Prevent **bank conflicts** using array padding (e.g., `[BLOCK_M][BLOCK_K + 1]`).
    *   **Registers:** Monitor register allocation per thread (max 255). Avoid **register spilling** to local memory (DRAM).
*   **Roofline Model Analysis:** Learn to determine if a kernel is compute-bound (optimize via instruction pipelining and Tensor Cores) or memory-bandwidth bound (optimize via tiling and fusion).

### 1.2 Primitive Custom Kernels to Implement
1.  **Vector Addition & Bias-Activation Fusion:** Build a fused `Bias-GeLU` or `SwiGLU` kernel in both CUDA C++ and OpenAI Triton.
2.  **Safe Softmax & Reduction:** Write a custom Softmax kernel. Use warp-shuffle instructions (`__shfl_down_sync`) for fast intra-warp reduction and shared memory staging for inter-warp reduction.
3.  **Fused Normalization (LayerNorm & RMSNorm):** Implement LayerNorm and RMSNorm forward and backward passes. Verify backprop gradients using PyTorch's `autograd.gradcheck`.
4.  **Tiled GEMM:** Implement a tiled matrix multiplication kernel using shared memory staging, double buffering, and Tensor Cores (`tl.dot()` in Triton or WMMA in CUDA).
5.  **FlashAttention-1 & 2:** Implement the forward and backward passes of FlashAttention. Write sequence tiling loops, manage online softmax denominators, and recompute activation states dynamically.

---

## 2. Distributed Scale Infrastructure (Megatron-LM & DeepSpeed)

Scaling model sizes requires distributing parameters, gradients, and optimizer states across clusters. You must master the math and mechanics of multi-GPU systems.

### 2.1 Parallelism Matrix

| Parallelism Type | Dimension Split | Communication Collective | Communication Frequency | Interconnect Requirement |
| :--- | :--- | :--- | :--- | :--- |
| **Tensor Parallelism (TP)** | Intra-Layer (Weights split) | All-Reduce | Extremely High (2 per layer) | High Bandwidth (NVLink) |
| **Pipeline Parallelism (PP)** | Inter-Layer (Sequential blocks) | Point-to-Point (Send/Recv) | Medium (Micro-batch edges) | Low (PCIe / Ethernet) |
| **Context Parallelism (CP)** | Sequence length dimension | All-to-All / P2P Ring | High (Warp attention passes) | High Bandwidth (NVLink) |
| **Expert Parallelism (EP)** | MoE Expert placement | All-to-All | High (Router gate steps) | High Bandwidth (NVLink) |
| **Data Parallelism (ZeRO-3)** | Optimizer, Grads, Params shards | All-Gather, Reduce-Scatter | High (Layer boundaries) | Medium (InfiniBand/RoCEv2) |

### 2.2 System Design Challenges
*   **Megatron-LM MLP Partitioning:** Derive how Column-Parallel (outputs split) and Row-Parallel (inputs split) linear layers are structured. Verify why this sequence requires exactly two `All-Reduces` per transformer block.
*   **Ring Attention (Context Parallelism):** Implement a circular point-to-point passing loop where Key/Value states are rotated around a virtual ring of GPUs to compute attention over sequences exceeding single-GPU limits.
*   **MoE Load Balancing:** Implement a routing layer with auxiliary losses (routing balance loss and router z-loss) to prevent routing collapse.
*   **NCCL Optimization:** Learn to diagnose collective network bottlenecks. Tune parameters:
    ```bash
    export NCCL_DEBUG=INFO
    export NCCL_BUFFSIZE=4194304
    export NCCL_NET_GDR_LEVEL=5 # Enable GPU Direct RDMA
    ```

---

## 3. Post-Training & Reinforcement Learning (GRPO & Alignment)

Post-training is the differentiator for reasoning models. You must master training models on feedback loops.

### 3.1 Group Relative Policy Optimization (GRPO)
GRPO eliminates the memory-heavy Critic network by calculating rewards relative to a sample group of completions generated from the same prompt.

```
       [ Prompt: "Find x: 2x + 4 = 10" ]
                      │
           ┌──────────┼──────────┐ (Sampling G=4)
           ▼          ▼          ▼
        [o_1]      [o_2]      [o_3]      [o_4]  (Completions)
          │          │          │          │
          ▼          ▼          ▼          ▼
        [r_1]      [r_2]      [r_3]      [r_4]  (Rule / Math Compiler Rewards)
          │          │          │          │
          └──────────┼──────────┴──────────┘
                     ▼
          [ Mean (μ) & StdDev (σ) ]
                     │
                     ▼
        Advantage: A_i = (r_i - μ) / σ
```

*   **The Loss Equation:**
    $$\mathcal{L}_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^G \left[ \min \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)} A_i, \text{clip} \left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}, 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta D_{KL}(\pi_\theta || \pi_{\text{ref}}) \right]$$
*   **KL Divergence:** Implement Schulman's unbiased estimator:
    $$D_{KL}(\pi_\theta || \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{\text{ref}}(o_i|q)}{\pi_\theta(o_i|q)} - 1$$
*   **Reward Hacking Prevention:** Design rule-based verifiers (e.g. testing program compilers or mathematical equivalence parsers) combined with strict KL penalties and length constraints.

---

## 4. Search-Based Reasoning & Inference Compute (o1 / DeepSeek-R1)

Reasoning models achieve scaling laws at inference time (test-time compute) by exploring paths, self-correcting, and evaluating steps.

### 4.1 Monte Carlo Tree Search (MCTS) over Tokens
*   **Selection:** Traverse the generation tree using the PUCT selection equation:
    $$\text{PUCT}(s, a) = Q(s, a) + C_{\text{puct}} P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)}$$
*   **Expansion & Rollout:** Query the token policy to expand nodes, perform rollouts, and evaluate the path's validity.
*   **Process Reward Models (PRMs):** Implement step-level rewards to score individual lines of logic.
*   **Reasoning Tokens:** Train the model via RL to generate explicit reasoning tokens (`<thought> ... </thought>`) to allow search strategies to converge naturally.

---

## 📅 The 12-Month Execution Roadmap

```
[Month 1-3: Fundamentals & Autograd] ──► [Month 4-6: Custom Kernels] ──► [Month 7-9: Scaling] ──► [Month 10-12: MCTS Reasoning]
```

### Months 1-3: Hardware Foundations & Math Derivations
*   **Goal:** Build unshakeable theoretical math and basic custom autograd systems.
*   **Derivations:** Derive gradients of Softmax, Cross-Entropy Loss, LayerNorm, and RMSNorm by hand weekly.
*   **Coding Projects:** 
    *   Build a custom autograd library (`Value` class with topological sorting).
    *   Write a basic tensor class in Python/NumPy with custom backward paths.
*   **Study Materials:** *Programming Massively Parallel Processors (Kirk & Hwu)*, *Fluent Python (Ramalho)*.

### Months 4-6: Custom GPU Primitive Construction
*   **Goal:** Learn OpenAI Triton and CUDA C++ to write and profile deep learning kernels.
*   **Coding Projects:**
    *   Write a fused `Bias-SwiGLU` activation kernel.
    *   Write custom forward/backward passes for `RMSNorm`.
    *   Implement forward/backward passes for `FlashAttention-2` in Triton.
*   **Profiling:** Run `nsys` and `ncu` on your kernels. Maximize occupancy, eliminate bank conflicts, and align memory access. Sweep configurations using `@triton.autotune`.
*   **Resources:** [GPU Mode lectures](https://github.com/gpu-mode/lectures).

### Months 7-9: Multi-GPU Distributed Training
*   **Goal:** Build scale infrastructure loops from scratch.
*   **Coding Projects:**
    *   Set up a distributed environment using PyTorch Distributed.
    *   Implement a Column-Parallel and Row-Parallel linear block.
    *   Implement a complete Group Relative Policy Optimization (GRPO) loop with Schulman's KL divergence calculation.
*   **Resources:** Megatron-LM codebase, DeepSpeed documentation.

### Months 10-12: Inference Search & Flagship Platform
*   **Goal:** Assemble reasoning pipelines and showcase your work.
*   **Coding Projects:**
    *   Build an inference-time MCTS tree search over token generations.
    *   Integrate a Process Reward Model to guide step-level selection.
    *   Train a small base model (e.g. Llama-3-8B) on a mathematical verification dataset using your custom GRPO trainer.
*   **Portfolio:** Document all codebase structures on GitHub, write deep technical blog posts explaining optimizations, and share benchmarks comparing custom kernel performance to compiled baselines.

---

## ⚡ Flagship Project Blueprint Files

The following reference implementations are provided inside the `src/` directory to serve as your code bases for this curriculum:
1.  **[parallelism.py](file:///home/user/my-app/src/parallelism.py):** Implements Megatron-LM style Column and Row Parallel linear layers using PyTorch distributed collectives.
2.  **[rl_grpo.py](file:///home/user/my-app/src/rl_grpo.py):** Implements a toy GRPO trainer incorporating group relative advantages and Schulman's KL estimator.
3.  **[mcts_search.py](file:///home/user/my-app/src/mcts_search.py):** Implements token-level Monte Carlo Tree Search using policy probabilities and value network score propagation.

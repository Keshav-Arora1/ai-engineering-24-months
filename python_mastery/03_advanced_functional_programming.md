# 🎛️ Advanced Functional Programming, Decorators & Generators

In high-throughput machine learning environments, functional paradigms allow developers to write **non-blocking asynchronous operations, memory-efficient data stream pipelines, and custom performance tracing decorators**. 

This document explores closures, decorators, generators, and coroutines, and how they apply directly to machine learning systems.

---

## 1. Closures & Scope Execution

A **closure** is a function that retains access to the namespace of its enclosing scope even after the outer function has completed execution. This state is stored inside the inner function's `__closure__` attribute as a tuple of `cell` objects holding the free variables.

### 1.1 Dynamic Learning Rate Schedulers
Closures are used to build learning rate decay schedules without maintaining global state variables or mutable class instances:

```python
def make_decay_scheduler(initial_lr: float, decay_rate: float):
    """
    Creates a learning rate scheduler using a Python closure.
    Remembers initial_lr and decay_rate in its __closure__ cell scope.
    """
    step_count = 0  # Free variable accessed by inner function

    def step():
        nonlocal step_count  # Declare nonlocal to modify scope variable
        lr = initial_lr / (1 + decay_rate * step_count)
        step_count += 1
        return lr

    return step
```

---

## 2. Advanced Decorators: Profiling & GPU Memory Tracing

A decorator is a design pattern that wraps a callable to modify its behavior. Advanced decorators can accept parameters, be implemented as classes, and manipulate call signatures.

### 2.1 Preserving Signature with `functools.wraps`
When writing decorators, you must use `functools.wraps(func)` to preserve the wrapped function's docstring, name, and parameter signature. This is critical for auto-documenting codebases and debuggers.

### 2.2 CUDA Memory & Latency Tracker Decorator
This production-ready decorator tracks both host execution latency and GPU VRAM changes across PyTorch operations:

```python
import time
import functools
import torch

def profile_cuda_kernel(warmup_runs: int = 5, reps: int = 20):
    """
    Parameterised decorator to benchmark PyTorch operations.
    Measures CUDA execution latency and active VRAM allocations.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # 1. Warm up the GPU
            for _ in range(warmup_runs):
                func(*args, **kwargs)
            torch.cuda.synchronize()

            # 2. Record initial metrics
            mem_before = torch.cuda.memory_allocated()
            
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            start_event.record()
            
            # Run target operations
            for _ in range(reps):
                out = func(*args, **kwargs)
                
            end_event.record()
            torch.cuda.synchronize()
            
            # Calculate average execution latency
            latency = start_event.elapsed_time(end_event) / reps
            mem_after = torch.cuda.memory_allocated()
            
            print(f"[PROFILE] '{func.__name__}':")
            print(f"  - Latency: {latency:.4f} ms")
            print(f"  - Net VRAM Change: {(mem_after - mem_before) / 1024**2:.4f} MB")
            return out
        return wrapper
    return decorator
```

### 2.3 Class-Based Profiler Decorator
Class-based decorators implement `__call__` to wrap targets, allowing you to maintain execution statistics directly on the decorator instance:

```python
class OperatorCallCounter:
    """Class-based decorator tracking layer execution metrics."""
    def __init__(self, func):
        self.func = func
        self.call_count = 0
        functools.update_wrapper(self, func)  # Safely bind metadata

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        return self.func(*args, **kwargs)
```

---

## 3. Generators & Coroutines: Streaming Data & Token Pipelines

Generators yield execution control back to the caller while preserving local variables, execution states, and instruction pointers in a frame object.

### 3.1 Memory-Efficient Streaming DataLoader
Loading large datasets (e.g. 50GB of text files) into RAM causes Out-Of-Memory (OOM) errors. Generators allow streaming batches from disk on-demand:

```python
from typing import Generator, List

def stream_text_batches(file_path: str, batch_size: int) -> Generator[List[str], None, None]:
    """
    Streams raw lines of text from disk on-demand,
    keeping only a single batch in memory.
    """
    batch = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = line.strip()
            if clean_line:
                batch.append(clean_line)
            if len(batch) == batch_size:
                yield batch
                batch = []  # Clear memory allocated for batch
        if batch:
            yield batch
```

### 3.2 Interactive Generation Loops with `send()` and `throw()`
Coroutines are generators that can receive data from the caller using `.send(value)` or receive exceptions via `.throw(exception)`. This is used to implement interactive generation loops (like token generation with early stopping):

```python
def token_generation_coroutine(vocab: List[str]) -> Generator[str, Optional[str], None]:
    """
    Token generator that yields text tokens.
    Accepts feedback inputs (like user stops or system interrupts) via .send().
    """
    import random
    print("[SYSTEM] Generation started.")
    try:
        while True:
            # Yield random token and wait for feedback
            token = random.choice(vocab)
            feedback = yield token
            
            if feedback == "STOP":
                print("[SYSTEM] Received stop signal. Terminating loop.")
                break
    except GeneratorExit:
        print("[SYSTEM] Generator closed.")
```

#### Utilizing the Coroutine:
```python
# Initialize coroutine
generator = token_generation_coroutine(["Hello", "world", "AGI", "is", "near", "cuda"])

# 1. Advance to first yield
first_token = next(generator) 

# 2. Send None or input feedback
second_token = generator.send(None)

# 3. Terminate loop dynamically from caller
generator.send("STOP")
```

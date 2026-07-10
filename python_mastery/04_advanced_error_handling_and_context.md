# 🛡️ Advanced Error Handling, Exception Chaining & Custom Context Managers

In production machine learning systems, robust error handling and resource management are critical. A crash during a 30-day training run can cost thousands of dollars, and failing to free GPU memory allocations causes Out-Of-Memory (OOM) leaks.

This document covers **exception propagation, traceback inspection, exception chaining**, and **custom context managers** designed specifically for GPU benchmarking and safe evaluation.

---

## 1. Exception Chaining & Propagation

CPython manages exceptions using an execution frame stack. When an exception is raised, it bubbles up the stack until caught by an `except` block.

### 1.1 Explicit Exception Chaining
When raising a custom exception from within a catch block, use `raise ... from` to chain the exceptions. This preserves the original traceback in the `__cause__` attribute, preventing context loss.

```python
import sys
import traceback

class ModelCompilationError(Exception):
    """Raised when graph compilation fails."""
    pass

def compile_model_graph():
    try:
        # Simulate PyTorch JIT compiler failure
        raise RuntimeError("CUDA out of memory in graph partition 0x4f3")
    except RuntimeError as err:
        # Chain exceptions explicitly to preserve debugging context
        raise ModelCompilationError("Failed to compile Triton kernel graph") from err
```

### 1.2 Inspecting Stack Traces Programmatically
You can capture and format stack traces without stopping execution using Python's `traceback` module, which is useful for logging cluster nodes errors during distributed training:

```python
def log_traceback():
    exc_type, exc_value, exc_tb = sys.exc_info()
    formatted_trace = traceback.format_exception(exc_type, exc_value, exc_tb)
    # Log the complete trace string as a single entry
    print("".join(formatted_trace))
```

---

## 2. Context Managers: Resource Control & Execution Blocks

Context managers configure runtime states when entering a block and restore states when exiting. They are implemented using:
1.  **Class-based protocol:** implementing `__enter__(self)` and `__exit__(self, exc_type, exc_val, exc_tb)`.
2.  **Generator-based protocol:** using the `@contextlib.contextmanager` decorator.

### 2.1 The Exception Suppression Protocol
If `__exit__` returns `True`, Python suppresses any exceptions raised inside the `with` block. If it returns `False` or `None`, the exception is propagated.

---

## 3. ML Systems Case Studies

### 3.1 Class-Based CUDA Profiling Context Manager
This context manager automates GPU execution timing using CUDA events to prevent host-device synchronization lag:

```python
import torch

class CUDAProfiler:
    """
    Context manager to profile execution times of CUDA operations.
    Maintains clean timing metrics using CUDA events.
    """
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        torch.cuda.synchronize()
        self.start_event.record()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_event.record()
        torch.cuda.synchronize()
        
        # Calculate execution latency in milliseconds
        latency = self.start_event.elapsed_time(self.end_event)
        
        if exc_type is not None:
            print(f"[PROFILE ERROR] '{self.operation_name}' failed after {latency:.4f} ms: {exc_val}")
            # Propagate the exception
            return False
            
        print(f"[PROFILE] '{self.operation_name}': {latency:.4f} ms")
        return True
```

#### Usage:
```python
with CUDAProfiler("Transformer Block Forward"):
    x = torch.randn(8, 1024, 2048, device="cuda")
    # Simulated layer multiplication
    y = torch.matmul(x, x.transpose(-2, -1)) 
```

### 3.2 Generator-Based Temporary VRAM Garbage Collector
Managing memory fragmentation is critical in deep learning. This generator-based context manager clears intermediate PyTorch cache allocations:

```python
import gc
from contextlib import contextmanager

@contextmanager
def temporary_vram_cleaner():
    """
    Safely handles GPU memory pooling.
    Clears the VRAM cache when exiting the block.
    """
    # Pre-checks
    mem_before = torch.cuda.memory_allocated()
    try:
        yield
    finally:
        # Force garbage collection
        gc.collect()
        torch.cuda.empty_cache()
        mem_after = torch.cuda.memory_allocated()
        freed = max(0, mem_before - mem_after)
        if freed > 0:
            print(f"[MEM] Cleaned {freed / 1024**2:.4f} MB of VRAM cache.")
```

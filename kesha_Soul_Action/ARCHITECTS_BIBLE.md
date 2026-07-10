# 📜 THE ARCHITECT'S BIBLE
## Execution Manual for `kesha_Soul_Action/` — Every File Specified

> **PURPOSE:** This document is the single source of truth. It tells the executing agent (Gemini or any model) EXACTLY what to write in every file. No improvising. No hallucinating. Follow this specification line by line.
>
> **HOW TO USE:** Copy one part at a time into a prompt. Say: *"Fill in every file in `py_king_part_X/` following these exact specifications. Do not deviate."*

---

## 🔴 GLOBAL RULES (APPLY TO EVERY FILE)

### Rules for ALL `.md` files:
1. Start with a single `#` title and a one-line description of what this document teaches.
2. Every concept MUST include a code snippet showing the concept in Python.
3. Every concept MUST explain WHY it matters for ML/AI engineering — not just what it is.
4. Use tables for comparisons. Use ASCII diagrams for memory layouts. Use LaTeX for math.
5. End each document with a "🔗 Connection to the North Star" section explaining how this topic connects to building AI systems at frontier labs.
6. Minimum length: 150 lines. If you write less, you are being lazy.

### Rules for ALL `.py` files:
1. Every `.py` file MUST be **fully runnable** with `python3 filename.py` using ONLY the Python standard library + NumPy. No PyTorch, no sklearn, no external deps unless the filename explicitly says otherwise (e.g., `03_lenet_pytorch.py`).
2. Every `.py` file MUST have a `if __name__ == "__main__":` block that demonstrates the code working with example data.
3. Every `.py` file MUST print output showing the code works (values, shapes, benchmarks, etc.).
4. Every function and class MUST have a docstring explaining what it does.
5. Use type hints on all function signatures.
6. Minimum length: 80 lines. If you write less, you are being lazy.
7. NO placeholder comments like `# TODO` or `# Implementation details...` or `pass`. Write the actual code.

### Rules for ALL `README.md` files inside parts:
1. State the part number, month, and week mapping.
2. List every file in the part with a one-line description.
3. List the learning objectives (5-8 bullet points).
4. List prerequisites (which previous parts must be completed first).
5. Estimated hours to complete.

---

## PART-BY-PART SPECIFICATIONS

---

# 📘 `py_king_part_1/` — Core Python (Month 1, Weeks 1-2)

## Markdown Files

### `01_data_structures.md`
**MUST COVER:**
- CPython `PyListObject` internal struct: `ob_item` pointer array, over-allocation growth formula
- CPython `PyTupleObject`: immutable, no over-allocation, free-list recycling for small tuples
- CPython `dict` split-table design (Python 3.6+): `indices` array + `entries` array, open addressing with perturbed probing formula: `j = ((5*j) + 1 + perturb) % size; perturb >>= 5`
- CPython `set`: same as dict without values
- Time complexity table: lookup, insert, delete for all 4 types
- Memory overhead comparison: Python list of floats vs NumPy array (24 bytes per PyFloatObject vs 4 bytes raw)
- ASCII diagram showing pointer indirection in lists vs contiguous memory in arrays
- Why this matters: CPU cache lines, SIMD, memory bandwidth — why PyTorch tensors are fast

### `02_oop.md`
**MUST COVER:**
- `__setattr__` / `__getattr__` / `__delattr__` hooks — how PyTorch `nn.Module` uses them to track parameters
- Full from-scratch `Module` class example with `_parameters` and `_modules` dicts
- Metaclasses: `type` as the default metaclass, `__new__` vs `__init__`, `ModelRegistry` pattern
- Descriptors: `__get__`, `__set__`, `__set_name__` — data vs non-data descriptors
- MRO: C3 linearization algorithm with formula, `super()` follows MRO not parent class
- `__slots__` for memory optimization
- `__repr__` / `__str__` / `__hash__` / `__eq__` — making objects behave correctly in sets/dicts

### `03_functional.md`
**MUST COVER:**
- Closures: free variables captured in `__closure__` cells, `nonlocal` keyword
- `map`, `filter`, `reduce` with lambda — when to use vs list comprehensions
- Decorators: `@decorator` syntax is sugar for `func = decorator(func)`
- `functools.wraps` — preserving `__name__`, `__doc__`, `__module__`
- Parameterized decorators (decorator factories): function returning decorator returning wrapper
- Class-based decorators implementing `__call__`
- Generators: `yield`, `yield from`, `__next__()`, `StopIteration`
- Coroutines: `.send(value)`, `.throw(exc)`, `.close()`
- Generator expressions vs list comprehensions — memory implications

### `04_error_handling.md`
**MUST COVER:**
- Exception hierarchy: `BaseException` → `Exception` → specific types
- `try` / `except` / `else` / `finally` execution flow
- Explicit chaining: `raise X from Y` — sets `__cause__`
- Implicit chaining: `__context__` set automatically when raising inside except
- `traceback` module: `format_exception`, `extract_tb`, programmatic stack inspection
- Custom exception classes with additional attributes
- When to use exceptions vs return codes in ML systems
- Real example: wrapping CUDA OOM errors with meaningful context

### `05_file_io_context.md`
**MUST COVER:**
- Context manager protocol: `__enter__` and `__exit__` — return value of `__exit__` controls exception suppression
- `@contextlib.contextmanager` generator-based alternative
- `mmap` module: memory-mapped files, zero-copy reads, why `safetensors` uses this
- `memoryview`: zero-copy slicing of binary buffers
- `struct` module: packing/unpacking binary data
- `pathlib` vs `os.path`
- Buffered vs unbuffered I/O, `io.BytesIO` / `io.StringIO`

### `06_venv_packaging.md`
**MUST COVER:**
- What a virtual environment actually is: symlinks + `pyvenv.cfg` + modified `sys.prefix`
- `sys.path` resolution order: script dir → PYTHONPATH → site-packages → stdlib
- `sys.modules` cache
- `pip install -e .` (editable installs) — how they work with `.egg-link` files
- `requirements.txt` pinning: `==` vs `>=` vs `~=`
- `pyproject.toml` as modern standard
- Lockfiles and reproducible builds

## Code Files (`code/`)

### `01_data_structures.py`
**MUST IMPLEMENT:**
- Function `trace_list_growth()`: append 100 items to a list, print `sys.getsizeof()` at every capacity change showing the over-allocation pattern
- Function `benchmark_boxing()`: create 10M floats as Python list vs `array.array('d')`, measure allocation time and memory with `sys.getsizeof`, measure `sum()` traversal time for both
- Print all results with formatted output

### `02_dict_internals.py`
**MUST IMPLEMENT:**
- Class `SimpleHashTable` with open addressing and linear probing: `__init__`, `__setitem__`, `__getitem__`, `__contains__`, `_hash()`, `_resize()`
- Function `collision_demo()`: insert keys that collide, print probe sequences
- Function `benchmark_lookup()`: compare lookup time of dict vs list for 100K elements
- Print collision counts and benchmark results

### `03_oop_module_system.py`
**MUST IMPLEMENT:**
- Class `Parameter` with `data`, `grad`, `name` attributes
- Class `Module` with `__setattr__` intercepting `Parameter` and `Module` assignments into `_parameters` and `_modules` dicts. Methods: `parameters()` (recursive generator), `__call__` → `forward()`, `named_parameters()`
- Class `Linear(Module)` with `weight` and `bias` Parameters, `forward()` doing matrix multiply
- Class `MLP(Module)` stacking two `Linear` layers
- Demo: instantiate MLP, print all named parameters

### `04_metaclass_registry.py`
**MUST IMPLEMENT:**
- Class `ModelRegistry(type)` with `registry = {}` class variable, `__new__` that auto-registers subclasses
- Class `BaseModel(metaclass=ModelRegistry)` with abstract `forward()`
- 3 concrete model classes registered automatically
- Function `build_model(name: str)` that looks up and instantiates from registry
- Demo: print registry contents, build model by string name

### `05_descriptors.py`
**MUST IMPLEMENT:**
- Class `Validated` descriptor with `__set_name__`, `__get__`, `__set__` that enforces type checking
- Class `RangeChecked` descriptor that enforces min/max bounds
- Class `TrainingConfig` using both descriptors for `learning_rate` (float, 0-1), `batch_size` (int, 1-4096), `epochs` (int, 1-1000)
- Demo: valid assignment works, invalid assignment raises TypeError/ValueError

### `06_decorators.py`
**MUST IMPLEMENT:**
- `@timer` decorator using `time.perf_counter`, prints execution time
- `@retry(max_attempts=3, delay=0.1)` parameterized decorator with exponential backoff
- `@cache` decorator (simple memoization using dict)
- `@validate_types` decorator that checks argument types against annotations
- Class decorator `CallCounter` with `__call__` and `.count` attribute
- Stacked decorator demo: `@timer @retry(3) def flaky_function()`
- All decorators use `functools.wraps`

### `07_generators.py`
**MUST IMPLEMENT:**
- `fibonacci()` infinite generator
- `stream_batches(data: list, batch_size: int)` yielding lists
- `read_chunks(text: str, chunk_size: int)` simulating file streaming
- `pipeline()` using `yield from` to chain generators
- Coroutine `accumulator()` that accepts values via `.send()` and yields running totals
- Memory comparison: list vs generator for 1M items using `sys.getsizeof`

### `08_closures.py`
**MUST IMPLEMENT:**
- `make_lr_scheduler(initial_lr, decay)` closure returning step function
- `make_counter(start=0)` closure returning increment/decrement/get functions
- `make_logger(prefix: str)` closure returning log function that prepends prefix
- Inspect `__closure__` cells and `__code__.co_freevars` of returned functions
- Demo all three with multiple calls showing state persistence

### `09_error_chaining.py`
**MUST IMPLEMENT:**
- Custom exceptions: `DataLoadError`, `PreprocessError`, `TrainingError`
- Function `load_data()` that raises `DataLoadError`
- Function `preprocess()` that catches `DataLoadError` and raises `PreprocessError from e`
- Function `train()` that catches `PreprocessError` and raises `TrainingError from e`
- Function `inspect_chain(exc)` that walks `__cause__` chain printing each level
- Demo: trigger the chain, catch final error, print full chain

### `10_context_managers.py`
**MUST IMPLEMENT:**
- Class `Timer` context manager: records start/end time, prints elapsed on exit
- Class `TempDirectory` context manager: creates temp dir on enter, deletes on exit
- Generator-based `@contextmanager` version of Timer called `timed_block(name)`
- `SuppressErrors(*exception_types)` context manager that suppresses specified exception types
- Demo: use all 4, including one where an exception is suppressed

### `11_file_io_mmap.py`
**MUST IMPLEMENT:**
- Function `write_binary_weights(path, weights_list)`: write list of floats as raw binary using `struct.pack`
- Function `read_with_copy(path)`: read entire file with `file.read()`, unpack with struct, return list
- Function `read_with_mmap(path)`: mmap the file, create `memoryview`, slice specific weight ranges without copying
- Benchmark: write 1M floats, compare read time and peak memory of copy vs mmap approaches
- Print timing and memory results

### `12_weekly_project.py`
**MUST IMPLEMENT:**
- CLI file organizer: takes a directory path as argument
- Scans all files, organizes them into subdirectories by extension (`.py` → `python/`, `.md` → `markdown/`, `.txt` → `text/`, etc.)
- Uses OOP: `FileOrganizer` class with `scan()`, `plan()` (dry run), `execute()` methods
- Uses context manager for safe directory operations
- Uses decorators for logging
- Handles errors gracefully with custom exceptions
- Accepts `--dry-run` flag
- Works on a temp directory with sample files for demo

---

# 📘 `py_king_part_2/` — Advanced Python (Month 1, Weeks 3-4)

## Markdown Files

### `01_threading_multiprocessing.md`
**MUST COVER:** GIL (what it is, when it releases), `threading.Thread`, `threading.Lock`/`RLock`, race conditions, `concurrent.futures.ThreadPoolExecutor`, `multiprocessing.Process`, `multiprocessing.Pool`, shared memory (`multiprocessing.Value`, `Array`), `Queue` for IPC, when to use threads (I/O bound) vs processes (CPU bound)

### `02_asyncio.md`
**MUST COVER:** Event loop, `async def`, `await`, `asyncio.gather`, `asyncio.create_task`, `asyncio.Semaphore` for throttling, `aiohttp` pattern, `asyncio.Queue`, why async is single-threaded but concurrent, comparison with threading

### `03_memory_gc.md`
**MUST COVER:** Reference counting (`sys.getrefcount`), reference cycles, generational GC (3 generations), `gc` module (`gc.collect()`, `gc.get_objects()`), `weakref`, `__slots__` memory savings, `__del__` destructor caveats, memory profiling with `tracemalloc`

### `04_profiling.md`
**MUST COVER:** `time.perf_counter` vs `time.time`, `timeit` module, `cProfile` with `pstats`, `line_profiler` concept, `tracemalloc` for memory, `sys.getsizeof` vs actual memory, profiling PyTorch models (torch.profiler concept)

### `05_design_patterns.md`
**MUST COVER:** Factory (model/optimizer creation from config strings), Strategy (swappable loss functions/optimizers), Observer (training hooks/callbacks), Singleton (global config), Builder (complex model construction), why patterns matter in ML codebases

### `06_testing.md`
**MUST COVER:** `unittest.TestCase`, `pytest` basics, fixtures (`@pytest.fixture`), parametrize (`@pytest.mark.parametrize`), mocking (`unittest.mock.patch`), testing ML code (deterministic seeds, shape checks, gradient checks), coverage reporting

## Code Files

### `01_threading_demo.py`
**MUST IMPLEMENT:** Race condition demo with shared counter (broken), then fixed with `Lock`. `ThreadPoolExecutor` processing 20 URLs (simulated with `time.sleep`). Print timing showing concurrency benefit.

### `02_multiprocessing_demo.py`
**MUST IMPLEMENT:** CPU-bound task (compute primes). Run sequentially vs `Pool(4).map()`. Print timing showing speedup. Shared `Value` counter incremented by multiple processes.

### `03_asyncio_downloader.py`
**MUST IMPLEMENT:** Async function simulating 20 HTTP downloads with `asyncio.sleep`. `Semaphore(5)` limiting concurrency. `asyncio.gather` to run all. Compare time: sequential sleep(20*0.5) vs async sleep(0.5 with semaphore). Print results.

### `04_gc_inspector.py`
**MUST IMPLEMENT:** Create reference cycle (A→B→A). Show `sys.getrefcount`. Show cycle not collected by refcount. Force `gc.collect()`, show it's collected. Demonstrate `weakref.ref` breaking cycles. Print all counts.

### `05_slots_benchmark.py`
**MUST IMPLEMENT:** Class `Regular` with `__dict__`, class `Slotted` with `__slots__`. Create 1M instances of each. Compare `sys.getsizeof` and total memory with `tracemalloc`. Print memory savings.

### `06_profiling_suite.py`
**MUST IMPLEMENT:** Function doing matrix operations (nested loops). Profile with `cProfile`, print top 10 by cumulative time. Profile with `tracemalloc`, print top 5 memory allocations. Profile with `timeit`, print average time.

### `07_factory_pattern.py`
**MUST IMPLEMENT:** `OptimizerFactory` that creates optimizer objects (SGD, Adam, RMSProp) from string names + config dicts. Each optimizer is a class with `step()` method. Factory has `register()` and `create()` methods. Demo: create all 3 from config.

### `08_observer_pattern.py`
**MUST IMPLEMENT:** `TrainingLoop` class (the subject). `Callback` base class. Concrete callbacks: `LossLogger`, `EarlyStopper`, `LRScheduler`. TrainingLoop notifies all callbacks on events: `on_epoch_start`, `on_epoch_end`, `on_batch_end`. Simulate 5 epochs with fake loss values.

### `09_strategy_pattern.py`
**MUST IMPLEMENT:** `Trainer` class accepting a `loss_strategy` and `optimizer_strategy`. Loss strategies: `MSELoss`, `CrossEntropyLoss`. Optimizer strategies: `SGDOptimizer`, `AdamOptimizer`. Each has `compute()` / `step()`. Trainer uses them interchangeably. Demo: swap strategies.

### `10_pytest_suite.py`
**MUST IMPLEMENT:** Test class for a `Calculator` (add, subtract, multiply, divide). Use `@pytest.mark.parametrize` for multiple inputs. Test division by zero raises `ZeroDivisionError`. Use a fixture for calculator instance. At least 10 test functions. Runnable with `pytest`.

### `11_web_scraper.py`
**MUST IMPLEMENT:** `WebScraper` class using `urllib.request` (no external deps). `fetch(url)` with retry logic and exponential backoff. `parse_links(html)` extracting `<a href>` with regex. Custom `FetchError` exception. Rate limiter using `time.sleep`. Demo: scrape a public HTML page (or use a hardcoded HTML string if no network).

### `12_download_manager.py`
**MUST IMPLEMENT:** `DownloadManager` with `ThreadPoolExecutor`. `DownloadTask` dataclass with url, destination, status. Progress tracking with callback. Simulated downloads using `time.sleep` + random data generation (no actual network needed). Queue-based task management. Demo: queue 10 downloads, run 3 concurrent, print progress.

---

# 📘 `py_king_part_3/` — Linear Algebra (Month 2, Weeks 1-2)

## Markdown: Cover vectors, matrices, tensor operations, broadcasting, eigendecomposition, SVD, PCA — all with mathematical notation and geometric intuition. Every concept must show the NumPy equivalent.

## Code Files

### `01_vector_ops.py` — Implement dot product, cross product, L1/L2/Linf norms, cosine similarity, vector projection — ALL from scratch using only lists, then verify against NumPy.
### `02_matrix_multiply.py` — Three implementations: naive O(n³), blocked/tiled, NumPy. Benchmark all three on 500x500 matrices. Print times.
### `03_matrix_inverse.py` — Gauss-Jordan elimination. Augment [A|I], row reduce to [I|A⁻¹]. Verify A @ A_inv ≈ I.
### `04_eigen_decomposition.py` — Power iteration for dominant eigenvalue/eigenvector. QR algorithm (simple version) for all eigenvalues. Verify against `numpy.linalg.eig`.
### `05_svd_from_scratch.py` — Compute SVD via eigendecomposition of AᵀA and AAᵀ. Verify A ≈ U @ Σ @ Vᵀ.
### `06_pca_from_scratch.py` — Standardize data → covariance matrix → eigendecompose → project. Use on Iris dataset (hardcoded or generated). Print explained variance ratios.
### `07_image_compression.py` — Load/generate a grayscale image matrix. Apply truncated SVD with k=5,10,20,50 components. Print reconstruction error for each k.
### `08_broadcasting_demo.py` — Demonstrate NumPy broadcasting rules with 10 examples of different shape combinations. Print shapes before and after operations.

---

# 📘 `py_king_part_4/` — Calculus & Optimization (Month 2, Weeks 3-4)

## Markdown: Derivatives, chain rule, partial derivatives, Jacobians, gradient vectors, gradient descent, loss surfaces, convexity, all three optimizers (SGD/Momentum/Adam) with full math, backpropagation derivation through a 3-layer network.

## Code Files

### `01_numerical_gradient.py` — Finite difference gradient: `(f(x+h) - f(x-h)) / 2h`. Test on `f(x) = x² + 3x`, multi-variable `f(x,y) = x²y + y³`. Compare with analytical.
### `02_gradient_descent.py` — GD on Rosenbrock function `f(x,y) = (1-x)² + 100(y-x²)²`. Track path. Print convergence. Optionally save trajectory coordinates.
### `03_sgd_momentum_adam.py` — Implement all three optimizers as classes with `step(params, grads)`. Run all on same 2D function. Print convergence comparison (iterations to reach threshold).
### `04_loss_landscape.py` — Create a simple 2-param model. Compute loss on a grid. Print loss values at grid points (or describe how to visualize with matplotlib).
### `05_autograd_engine.py` — **CRITICAL FILE.** Implement `Value` class (like Karpathy's micrograd): `__add__`, `__mul__`, `__pow__`, `__neg__`, `__sub__`, `__truediv__`, `relu()`, `tanh()`. Each stores `_backward` closure. `backward()` method does topological sort then calls `_backward` in reverse. Demo: compute `y = (2x + 3)² `, call `backward()`, print `dy/dx`.
### `06_backprop_mlp.py` — 3-layer MLP (input→hidden1→hidden2→output) in pure NumPy. Forward: `Z = W @ X + b`, `A = relu(Z)`. Backward: derive all gradients on paper, implement. Train on XOR problem. Print loss decreasing.
### `07_computational_graph.py` — Build explicit graph: `Node` class with `op`, `inputs`, `value`, `grad`. Functions `add(a,b)`, `mul(a,b)`, `relu(a)` create nodes. `topological_sort()` and `backward()` on the graph. Print node values and gradients.

---

# 📘 `py_king_part_5/` — Core DSA (Month 3, Weeks 1-2)

## Code Files — IMPLEMENT FULLY FROM SCRATCH, NO LIBRARY SHORTCUTS:

### `01_linked_list.py` — `Node`, `SinglyLinkedList` (append, prepend, delete, search, reverse, print), `DoublyLinkedList` with same ops. Demo with 10 elements.
### `02_stack_queue.py` — `Stack` (push, pop, peek, is_empty), `Queue` (enqueue, dequeue), `Deque` (both ends). All using linked list internally, not Python list.
### `03_hash_table.py` — Open addressing with linear probing. Handle resize at 0.7 load factor. `__setitem__`, `__getitem__`, `__delitem__`, `__contains__`. Demo with 20 inserts including collisions.
### `04_binary_search_tree.py` — `insert`, `search`, `delete` (all 3 cases), `inorder`/`preorder`/`postorder` traversal, `find_min`, `find_max`. Demo with 15 elements.
### `05_avl_tree.py` — Extend BST with balance factor tracking, `left_rotate`, `right_rotate`, auto-rebalance on insert. Print tree structure showing balance factors.
### `06_min_max_heap.py` — Array-based binary heap. `heapify`, `push`, `pop`, `peek`. Both min-heap and max-heap variants. `heapsort()` function. Demo with 20 elements.
### `07_graph_bfs_dfs.py` — `Graph` class with adjacency list. `add_edge` (directed + undirected). `bfs(start)`, `dfs(start)` (iterative + recursive). `has_cycle()`. Connected components. Demo on a graph with 10 nodes.
### `08_dijkstra.py` — Dijkstra's shortest path using min-heap priority queue. `shortest_path(start, end)` returns distance + path. Demo on weighted graph with 8 nodes.
### `09_dp_patterns.py` — Implement 10 classic DP problems: fibonacci, climbing stairs, coin change, 0/1 knapsack, longest common subsequence, longest increasing subsequence, edit distance, matrix chain multiplication, subset sum, rod cutting. Each as a function with memoization + tabulation variants.
### `10_sorting.py` — Implement: bubble, selection, insertion, merge, quick, heap, counting, radix sort. Print comparison of all on same random array of 10K elements (time each).
### `11_search_engine.py` — Build inverted index from a list of 10 hardcoded "documents" (strings). Implement `tf_idf(term, doc, corpus)`. `search(query)` returns ranked documents. Demo: index documents, search 3 queries, print ranked results.

---

# 📘 `py_king_part_6/` — Applied Algorithms (Month 3, Weeks 3-4)

## Code: `01_greedy_problems.py` (activity selection, fractional knapsack, Huffman coding with tree), `02_divide_conquer.py` (Karatsuba multiplication, merge sort count inversions), `03_backtracking.py` (N-Queens all solutions, Sudoku solver), `04_bit_tricks.py` (count bits, is power of 2, single number XOR, generate all subsets via bitmask), `05_kmp.py` (failure function + pattern search), `06_rabin_karp.py` (rolling hash), `07_trie.py` (insert, search, startsWith, autocomplete returning top-k), `08_huffman_coding.py` (build tree, encode string to bits, decode bits to string, print compression ratio), `09_pathfinding_viz.py` (A* on a 2D grid with obstacles, print grid showing path with characters)

---

# 📘 `py_king_part_7/` — Supervised ML from Scratch (Month 4, Weeks 1-2)

## ALL ALGORITHMS IN PURE NUMPY. NO SKLEARN.

### `01_linear_regression.py` — Normal equation: `w = (XᵀX)⁻¹Xᵀy`. GD version with configurable learning rate. L2 regularization. Train on synthetic data `y = 3x₁ + 2x₂ + 1 + noise`. Print weights (should be close to [3, 2, 1]), MSE.
### `02_logistic_regression.py` — Sigmoid, binary cross-entropy loss, gradient descent. Decision boundary. Train on synthetic 2-class data. Print accuracy, loss curve values.
### `03_decision_tree.py` — CART with Gini impurity. Recursive splitting. Configurable max_depth. `predict()` method. Train on synthetic data. Print tree structure (text-based) and accuracy.
### `04_random_forest.py` — Bootstrap sampling + random feature subset + majority voting. Uses `03_decision_tree.py`'s tree. `n_estimators`, `max_features` params. Compare single tree vs forest accuracy.
### `05_svm.py` — Simplified SMO or sub-gradient descent SVM. Linear kernel. Train on linearly separable synthetic data. Print support vectors and accuracy.
### `06_knn.py` — Euclidean distance, brute-force + optional KD-tree. `predict()` with configurable k. Train/test on synthetic data. Print accuracy for k=1,3,5,7.
### `07_naive_bayes.py` — Gaussian Naive Bayes: compute class priors + per-feature mean/variance. `predict()` using log probabilities. Train on synthetic data. Print accuracy.
### `08_adaboost.py` — AdaBoost with decision stumps. `n_estimators` configurable. Track sample weights across rounds. Print accuracy improving across rounds.
### `09_housing_kaggle.py` — End-to-end pipeline: generate synthetic housing data (features: sqft, bedrooms, age, location_score → price). Split train/test. Feature scaling. Train linear regression + random forest. Evaluate MSE, R². Print comparison.

---

# 📘 `py_king_part_8/` — Unsupervised + Evaluation + Production (Month 4, Weeks 3-4)

## Code: `01_kmeans.py` (K-means with k-means++ init, elbow method printing inertia for k=2..10), `02_dbscan.py` (epsilon-neighborhood, core/border/noise point classification), `03_gmm.py` (EM algorithm: E-step responsibilities, M-step update means/covariances/weights, iterate until convergence), `04_tsne.py` (compute pairwise affinities, gradient descent on KL divergence — simplified version), `05_cross_validation.py` (k-fold, stratified k-fold from scratch, leave-one-out), `06_hyperparameter.py` (grid search and random search over a parameter grid, print best params), `07_feature_pipeline.py` (StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder — all from scratch), `08_model_api.py` (simple HTTP server using `http.server` that loads a trained model dict and returns predictions on POST requests — no Flask needed), `09_anomaly_detection.py` (Z-score method + Isolation Forest simplified), `10_ml_pipeline.py` (chain: generate data → split → scale → train model → evaluate → print report)

---

# 📘 `py_king_part_9/` — Neural Networks from Scratch (Month 5, Weeks 1-2)

## ALL PURE NUMPY. THIS IS THE MOST CRITICAL PART.

### `01_perceptron.py` — Single perceptron learning AND, OR, NAND gates. Step activation. Print weight updates and final learned weights.
### `02_mlp_numpy.py` — **THE BIG ONE.** Class `Layer` with `forward(X)` and `backward(dout)`. Class `MLP` stacking layers. ReLU activation. Xavier initialization. Train on synthetic spiral dataset (generate 2D data with 3 classes). Print loss decreasing over 1000 epochs. Print final accuracy (should be >80%).
### `03_activations.py` — Implement: sigmoid, tanh, relu, leaky_relu, elu, swish, softmax. Each as function + derivative function. Print values and derivatives for x in [-3, -1, 0, 1, 3].
### `04_loss_functions.py` — MSE, Binary Cross-Entropy, Categorical Cross-Entropy, Hinge Loss. Each with gradient. Numerical gradient check against analytical. Print max error (should be < 1e-5).
### `05_optimizers.py` — SGD, Momentum (velocity tracking), Adam (m and v running averages with bias correction). Each as class with `step(params, grads)`. Train simple quadratic: minimize f(x,y) = x² + 2y². Print convergence comparison.
### `06_nn_library.py` — Mini framework: `Layer` (Dense, ReLU, Softmax), `Loss` (CrossEntropy), `Optimizer` (Adam), `Sequential` model with `.add()`, `.fit(X, y, epochs)`, `.predict(X)`. Clean API. Demo: train on XOR.
### `07_mnist_numpy.py` — Load MNIST (provide function to generate synthetic MNIST-like data if can't download). 784→128→64→10 MLP. Batch training. Print accuracy per epoch. Target: >90% accuracy.
### `08_gradient_checker.py` — For any function `f(params) → loss`, compute numerical gradient and compare against analytical. `check_gradient(model, X, y)` prints max relative error per parameter. Should be < 1e-5.

---

# 📘 `py_king_part_10/` — CNNs, RNNs & PyTorch (Month 5-6)

## Code: `01_conv2d_numpy.py` (implement 2D convolution with padding/stride in NumPy), `02_pooling_numpy.py` (max pool, avg pool from scratch), `03_lenet_pytorch.py` (**PyTorch allowed** — LeNet-5, train on MNIST if available or synthetic), `04_resnet_scratch.py` (**PyTorch** — ResNet-18 with skip connections from scratch), `05_rnn_numpy.py` (vanilla RNN in NumPy, char-level text gen on hardcoded Shakespeare text), `06_lstm_numpy.py` (LSTM cell: forget/input/output gates from scratch in NumPy), `07_pytorch_custom_ds.py` (**PyTorch** — custom Dataset + DataLoader), `08_pytorch_autograd.py` (**PyTorch** — custom autograd Function with forward/backward), `09_style_transfer.py` (**PyTorch** — neural style transfer concept with Gram matrices), `10_time_series.py` (**PyTorch** — LSTM for sine wave prediction)

---

# 📘 `py_king_part_11/` — Transformers (Month 7)

## THE TRANSFORMER FILES. EVERY COMPONENT SEPARATE.

### `01_self_attention.py` — Scaled dot-product attention: `softmax(QKᵀ/√d_k) @ V`. Pure PyTorch. Print attention weights matrix shape and values.
### `02_multi_head.py` — Split into h heads, apply attention per head, concatenate, project with W_o. Verify output shape.
### `03_positional_encoding.py` — Sinusoidal encoding + RoPE (Rotary Position Embedding). Print first 10 positions showing the pattern.
### `04_layer_norm.py` — LayerNorm and RMSNorm from scratch. Compare outputs with `torch.nn.LayerNorm`. Print max difference (should be < 1e-5).
### `05_bpe_tokenizer.py` — **Pure Python, no libraries.** Build BPE: start with character vocab, iteratively merge most frequent pairs. `train(corpus, vocab_size)`, `encode(text) → ids`, `decode(ids) → text`. Demo on a paragraph of text.
### `06_transformer_block.py` — Full block: Multi-Head Attention → Add & Norm → FFN (up-project, GeLU, down-project) → Add & Norm. Verify shapes.
### `07_gpt_from_scratch.py` — **PyTorch.** Full GPT-2 style: token embedding + positional embedding + N transformer blocks + LM head. Causal mask. Train on hardcoded Shakespeare text (at least 10K chars). Generate text. Print generated samples.
### `08_bert_from_scratch.py` — **PyTorch.** BERT encoder with MLM head. Mask 15% of tokens, predict them. Train on short corpus. Print MLM accuracy.
### `09_attention_viz.py` — Extract attention weights from a trained model, print them as a formatted matrix or ASCII heatmap showing which tokens attend to which.
### `10_flash_attention.py` — Conceptual implementation: tiled attention showing the block-wise computation pattern. Compare output with standard attention. Print that outputs match within tolerance.

---

# 📘 `py_king_part_12/` to `py_king_part_19/` — Follow the same pattern.

For parts 12-16, every code file specification follows the same discipline:
- **Part 12 (LLMs):** LoRA from scratch = low-rank matrix injection into Linear layers. KV-cache = store past key/value tensors to avoid recomputation. RAG = embed documents → cosine similarity retrieval → prompt concatenation.
- **Part 13 (Audio/VAD):** FFT from scratch using Cooley-Tukey recursion. MFCC = pre-emphasis → frame → window → FFT → mel filterbank → log → DCT. VAD energy = RMS per frame > threshold. VAD LSTM = train on labeled speech/silence frames.
- **Part 14 (Vision):** ViT = split image into patches → linear projection → add CLS token → transformer encoder → classify from CLS.
- **Part 15 (MLOps):** Practical scripts — Dockerfile, data pipeline with validation, model monitoring with statistical tests.
- **Part 16 (Agents):** ReAct loop = `think() → act() → observe()` cycle with tool execution.

For parts 17-19 (Projects, Portfolio, Jobs), the specifications in the skeleton are sufficient — these are project templates and document templates, not learning modules.

---

# 📘 SUPPORT FILES

### `kesha_Soul_Action/README.md`
Master index. Link to every part. Show the phase/month/part mapping table. Include the "How to use this repo" section.

### `kesha_Soul_Action/PROGRESS_TRACKER.md`
Checkbox list: one section per month (18 months). Each month has weekly checkboxes. Each week lists the specific files to complete. Format: `- [ ] Week 1: Complete py_king_part_1/code/01-04`

### `kesha_Soul_Action/18_month_roadmap.md`
Copy the full original roadmap that was provided by the user (the complete 10-part plan with daily schedules, target companies, financial planning, etc.)

### `resources/books.md` — List 15 books with priority order and which part they map to.
### `resources/courses.md` — List 10 free + 5 paid courses with URLs and which part they map to.
### `resources/youtube.md` — List 15 channels with specific video recommendations per part.
### `resources/communities.md` — Discord servers, Reddit subs, Twitter accounts.
### `resources/tools.md` — Dev tools, ML tools, deployment tools with which part they're needed.
### `resources/financial_plan.md` — Monthly budget, income strategies, expected ROI.

### `mindset/daily_framework.md` — Morning review, study protocol, evening reflection — the exact routine.
### `mindset/failure_recovery.md` — Tutorial hell, burnout, imposter syndrome — symptoms and recovery protocols.
### `mindset/weekly_schedule.md` — Hour-by-hour Mon-Sun schedule for foundation phase and project phase.
### `mindset/monthly_checkpoints.md` — Checkpoint criteria for months 3, 6, 9, 12, 15, 18.

---

## 🎯 EXECUTION ORDER FOR GEMINI

When you hand this to Gemini, use this exact sequence:

1. **First session:** Fill `kesha_Soul_Action/README.md`, `PROGRESS_TRACKER.md`, `18_month_roadmap.md`
2. **Second session:** Fill all files in `py_king_part_1/` (6 markdown + 12 python)
3. **Third session:** Fill all files in `py_king_part_2/` (6 markdown + 12 python)
4. **Continue one part per session** through part 19
5. **Final session:** Fill `resources/` and `mindset/` files
6. **After each session:** `git add -A && git commit -m "feat: populate py_king_part_X" && git push`

> **ESTIMATED TOTAL SESSIONS:** 22-25 Gemini sessions to fill every file.

---

*This document was authored as the master architectural specification. Every file. Every function. Every class. No ambiguity. Follow it exactly.*

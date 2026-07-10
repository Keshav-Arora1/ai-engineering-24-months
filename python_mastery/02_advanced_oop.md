# 🏗️ Advanced Object-Oriented Programming: Designing PyTorch-Style Systems

In high-performance deep learning libraries, Object-Oriented Programming (OOP) is not used for business logic representation; it is used to build **hierarchical modular components, register parameter states, and construct dynamic layers**. 

This document explores how Python's low-level object model (MRO, Metaclasses, Magic Methods, and Descriptors) allows us to design modular frameworks like PyTorch's `nn.Module`.

---

## 1. Magic Methods & Dynamic State Tracking

PyTorch modules do not keep parameters or child layers in standard class attributes. They intercept attribute assignment to register parameters, buffers, and submodules.

### 1.1 Custom Attribute Interception
When you write `self.linear = nn.Linear(10, 10)` in PyTorch, Python calls the magic method `__setattr__(self, name, value)`. Intercepting this call allows modules to dynamically identify parameter variables and stage them for optimization.

Below is a complete, from-scratch Python framework implementing this behavior:

```python
class Parameter:
    """Represents a learnable weight tensor."""
    def __init__(self, data):
        self.data = data
        self.grad = None


class Module:
    """
    A simplified, from-scratch PyTorch nn.Module equivalent.
    Tracks parameters and submodules automatically using __setattr__ hooks.
    """
    def __init__(self):
        # Bypass custom __setattr__ during initialization to populate internal storage
        self.__dict__['_parameters'] = {}
        self.__dict__['_modules'] = {}

    def __setattr__(self, name: str, value):
        # 1. Intercept Parameter registrations
        if isinstance(value, Parameter):
            self._parameters[name] = value
        # 2. Intercept Submodule registrations
        elif isinstance(value, Module):
            self._modules[name] = value
        # 3. Handle normal attributes
        else:
            super().__setattr__(name, value)

    def __getattr__(self, name: str):
        # Fallback when attribute is not in normal __dict__
        if name in self._parameters:
            return self._parameters[name]
        if name in self._modules:
            return self._modules[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def parameters(self):
        """Recursively yields all parameters in this module and submodules."""
        for param in self._parameters.values():
            yield param
        for module in self._modules.values():
            yield from module.parameters()

    def __call__(self, *args, **kwargs):
        # Enforce that subclasses must implement forward()
        if hasattr(self, 'forward'):
            return self.forward(*args, **kwargs)
        raise NotImplementedError("Subclasses must implement forward()")
```

---

## 2. Metaclasses for Global Layer Registries

A metaclass is a class that defines how a class behaves. In ML frameworks, metaclasses are used to automatically register model layers in a global catalog (registry pattern), enabling configuration-driven model construction.

```python
class ModelRegistry(type):
    """
    Metaclass that automatically registers newly defined models
    into a central repository for instant configuration loading.
    """
    registry = {}

    def __new__(cls, name, bases, attrs):
        # Instantiate the new class object
        new_class = super().__new__(cls, name, bases, attrs)
        # Avoid registering base template classes
        if name != "BaseModel":
            cls.registry[name] = new_class
        return new_class


class BaseModel(metaclass=ModelRegistry):
    def forward(self, x):
        raise NotImplementedError


# Defining custom models automatically registers them in ModelRegistry.registry
class LlamaBlock(BaseModel):
    def forward(self, x):
        return x + 1


class MistralBlock(BaseModel):
    def forward(self, x):
        return x * 2

# Loading dynamically from config string
def build_block(block_name: str, *args, **kwargs):
    if block_name not in ModelRegistry.registry:
        raise ValueError(f"Unknown block: {block_name}")
    return ModelRegistry.registry[block_name](*args, **kwargs)
```

---

## 3. Descriptors: Custom Property Validation

Descriptors allow you to customize how attributes are accessed, set, and deleted. They are critical for managing parameter state restrictions, frozen layers, and datatype boundaries.

```python
class TypedTensorDescriptor:
    """
    Ensures that values assigned to model parameters are valid PyTorch Tensors
    and conform to specific numeric type bounds.
    """
    def __init__(self, name: str, expected_type):
        self.name = f"_{name}"
        self.expected_type = expected_type

    def __get__(self, instance, owner):
        if instance is None:
            return self
        return getattr(instance, self.name, None)

    def __set__(self, instance, value):
        # Enforce type constraints at assignment
        if not isinstance(value, self.expected_type):
            raise TypeError(f"Attribute '{self.name[1:]}' must be of type {self.expected_type.__name__}")
        setattr(instance, self.name, value)


class LinearLayer:
    # Explicitly binding properties using descriptors
    weights = TypedTensorDescriptor("weights", Parameter)
    bias = TypedTensorDescriptor("bias", Parameter)

    def __init__(self, w_data, b_data):
        self.weights = Parameter(w_data)
        self.bias = Parameter(b_data)
```

---

## 4. Method Resolution Order (MRO) & C3 Linearization

Python resolves multiple inheritance hierarchies using the **C3 Linearization** algorithm to build the Method Resolution Order (MRO).

### 4.1 C3 Linearization Mechanics
For a class $C$ inheriting from bases $B_1, B_2, \dots, B_n$, the linearization $L(C)$ is:
$$L(C) = [C] + \text{merge}(L(B_1), L(B_2), \dots, L(B_n), [B_1, B_2, \dots, B_n])$$

The merge operation selects the first head of the lists that does not appear in the tail of any other list. If a class configuration violates this layout, Python raises a `TypeError: Cannot create a consistent method resolution order (MRO)`.

### 4.2 Multi-Agent Architecture Case Study
In multi-agent systems, classes frequently share base classes:

```python
class Agent:
    def act(self):
        return "Base Action"

class ReasoningAgent(Agent):
    def act(self):
        return f"Think -> {super().act()}"

class ToolUseAgent(Agent):
    def act(self):
        return f"Execute Tool -> {super().act()}"

# Multiple inheritance combines behaviors using cooperatively calling super()
class AutonomousAgent(ReasoningAgent, ToolUseAgent):
    pass

# AutonomousAgent().act() executes:
# Think -> Execute Tool -> Base Action
# Because the MRO is: [AutonomousAgent, ReasoningAgent, ToolUseAgent, Agent, object]
```
> [!IMPORTANT]
> **Super Execution:** In Python, `super()` does not call the parent class in the source code; it calls the **next class in the MRO** of the instantiated object. This allows cooperative multiple inheritance patterns to sequence correctly.

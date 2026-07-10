import torch
import torch.nn as nn
import torch.distributed as dist

class ColumnParallelLinear(nn.Module):
    """
    Column Parallel Linear Layer.
    Splits the weight matrix along the columns (output features dimension).
    Each rank computes a chunk of the output features.
    
    W = [W_1, W_2, ..., W_n] where W_i shape is [out_features // world_size, in_features]
    Output_i = X * W_i^T + bias_i
    """
    def __init__(self, in_features: int, out_features: int, group=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group = group
        self.world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        self.rank = dist.get_rank(group) if dist.is_initialized() else 0
        
        assert out_features % self.world_size == 0, "out_features must be divisible by world_size"
        self.split_out_features = out_features // self.world_size
        
        # Initialize partition weights
        self.weight = nn.Parameter(torch.empty(self.split_out_features, in_features))
        self.bias = nn.Parameter(torch.empty(self.split_out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Output size: [Batch, SeqLen, split_out_features]
        output_parallel = torch.matmul(x, self.weight.t()) + self.bias
        return output_parallel


class RowParallelLinear(nn.Module):
    """
    Row Parallel Linear Layer.
    Splits the weight matrix along the rows (input features dimension).
    Requires an All-Reduce sum across the TP group to compile final results.
    
    W = [W_1; W_2; ...; W_n] where W_i shape is [out_features, in_features // world_size]
    Output = Sum_i(X_i * W_i^T) + bias
    """
    def __init__(self, in_features: int, out_features: int, group=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group = group
        self.world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        
        assert in_features % self.world_size == 0, "in_features must be divisible by world_size"
        self.split_in_features = in_features // self.world_size
        
        # Initialize partition weights
        self.weight = nn.Parameter(torch.empty(out_features, self.split_in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input 'x' must already be split across the features dimension: [Batch, SeqLen, split_in_features]
        # Perform local matrix multiplication
        output_parallel = torch.matmul(x, self.weight.t())
        
        # All-Reduce sum across model parallel group to get full output
        if self.world_size > 1:
            dist.all_reduce(output_parallel, op=dist.ReduceOp.SUM, group=self.group)
        
        output = output_parallel + self.bias
        return output


class MegatronMLP(nn.Module):
    """
    Megatron MLP layer: ColumnParallel -> GeLU -> RowParallel.
    Ensures that only a single All-Reduce communication step occurs during the forward pass.
    """
    def __init__(self, hidden_size: int, ffn_hidden_size: int, group=None):
        super().__init__()
        self.dense_h_to_4h = ColumnParallelLinear(hidden_size, ffn_hidden_size, group=group)
        self.gelu = nn.GELU()
        self.dense_4h_to_h = RowParallelLinear(ffn_hidden_size, hidden_size, group=group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [Batch, SeqLen, HiddenSize]
        h = self.dense_h_to_4h(x)
        h = self.gelu(h)
        output = self.dense_4h_to_h(h)
        # output is [Batch, SeqLen, HiddenSize] (fully accumulated due to All-Reduce inside RowParallel)
        return output

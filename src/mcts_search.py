import math
from typing import Dict, Tuple, Optional

class MCTSNode:
    """
    A single node representing a token-level state in the reasoning search tree.
    """
    def __init__(self, token_seq: Tuple[int, ...], prior: float, parent: Optional['MCTSNode'] = None):
        self.token_seq = token_seq
        self.prior = prior
        self.parent = parent
        self.children: Dict[int, 'MCTSNode'] = {}
        self.visit_count = 0
        self.total_value = 0.0

    @property
    def Q(self) -> float:
        """Estimated state-action value."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


class MCTSSearch:
    """
    Inference-time search pipeline combining Policy and Value models.
    """
    def __init__(self, policy_fn, value_fn, c_puct: float = 1.4, max_depth: int = 20):
        self.policy_fn = policy_fn  # Returns dict of {token: prob}
        self.value_fn = value_fn    # Returns float value estimation
        self.c_puct = c_puct
        self.max_depth = max_depth

    def get_puct(self, node: MCTSNode, child: MCTSNode) -> float:
        u = self.c_puct * child.prior * (math.sqrt(node.visit_count) / (1 + child.visit_count))
        return child.Q + u

    def select(self, node: MCTSNode) -> MCTSNode:
        current = node
        while len(current.children) > 0:
            best_score = -float('inf')
            best_child = None
            for child in current.children.values():
                score = self.get_puct(current, child)
                if score > best_score:
                    best_score = score
                    best_child = child
            if best_child is None:
                break
            current = best_child
        return current

    def expand(self, node: MCTSNode):
        probs = self.policy_fn(node.token_seq)
        for token, prob in probs.items():
            if token not in node.children:
                next_seq = node.token_seq + (token,)
                node.children[token] = MCTSNode(next_seq, prior=prob, parent=node)

    def simulate(self, node: MCTSNode) -> float:
        return self.value_fn(node.token_seq)

    def backpropagate(self, node: MCTSNode, value: float):
        current = node
        while current is not None:
            current.visit_count += 1
            current.total_value += value
            current = current.parent

    def search(self, root_tokens: Tuple[int, ...], num_simulations: int) -> Tuple[int, ...]:
        root = MCTSNode(root_tokens, prior=1.0)
        
        for _ in range(num_simulations):
            leaf = self.select(root)
            
            if len(leaf.token_seq) - len(root_tokens) < self.max_depth:
                self.expand(leaf)
                if len(leaf.children) > 0:
                    leaf = list(leaf.children.values())[0]
            
            value = self.simulate(leaf)
            self.backpropagate(leaf, value)

        best_token = max(root.children.items(), key=lambda item: item[1].visit_count)[0]
        return root_tokens + (best_token,)

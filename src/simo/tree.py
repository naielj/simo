"""Tree and Node data structures for phylogenetic trees.

Includes Newick parser for tree construction.
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, List, Optional, Union

import dendropy

from simo.sequence import Sequence

if TYPE_CHECKING:
    from simo.unified.sequence import EvolvingSequence

logger = logging.getLogger(__name__)


class Node:
    def __init__(self, name: str = "", sequence: Union[Sequence, EvolvingSequence, None] = None):
        self.name: str = name
        self.sequence: Union[Sequence, EvolvingSequence, None] = sequence
        self.children: List["Node"] = []
        self.parent: Optional["Node"] = None
        self.distance_to_parent: float = 0.0

    def __str__(self):
        if self.is_leaf():
            return f"{self.name}" + "\n"
        return f"{self.name}\n" + "".join(str(child) for child in self.children)

    def __repr__(self):
        return str(self.name)

    def __contains__(self, node):
        if self.name == node:
            return True
        return any(node in child for child in self.children)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Node):
            return False
        return self.name == other.name

    def add_child(self, child_node, distance_to_parent=0.0):
        if child_node is None:
            raise ValueError("child_node parameter is required and cannot be None")
        if not isinstance(child_node, Node):
            raise TypeError(f"child_node must be a Node instance, got {type(child_node)}")
        if child_node is self:
            raise ValueError("A node cannot be added as a child to itself.")
        if distance_to_parent < 0:
            raise ValueError("distance_to_parent must be non-negative")

        # TODO: allow same child twice? undecided yet
        self.children.append(child_node)
        child_node.distance_to_parent = distance_to_parent
        child_node.parent = self

    def is_root(self):
        return self.parent is None

    def is_leaf(self):
        return not self.children

    def _str_indented(self, depth: int):
        str_so_far = " " * depth + f"{self.name}\n"
        for child in self.children:
            str_so_far += child._str_indented(depth + 1)
        return str_so_far

    def pre_order(self, result=None):
        if result is None:
            result = []
        result.append(self.name)
        for child in self.children:
            child.pre_order(result)
        return result

    def _to_newick(self):
        if self.is_leaf():
            return f"{self.name}:{self.distance_to_parent}"
        else:
            child_newicks = [child._to_newick() for child in self.children]
            if self.is_root():
                return f"({','.join(child_newicks)})"
            else:
                return f"({','.join(child_newicks)}):{self.distance_to_parent}"


class Tree:
    def __init__(self, root):
        if root is None:
            raise ValueError("root parameter is required and cannot be None")
        if not isinstance(root, Node):
            raise TypeError(f"root must be a Node instance, got {type(root)}")
        
        self.root = root

    def __contains__(self, node: "Node"):
        return node in self.root

    def __str__(self):
        return self.root._str_indented(0)

    def is_empty(self):
        return self.root is None

    def pre_order(self):
        return self.root.pre_order(result=None)

    def __len__(self):
        return self._count_nodes(self.root)

    def _count_nodes(self, node: Optional[Node]) -> int:
        if node is None:
            return 0
        return 1 + sum(self._count_nodes(child) for child in node.children)

    def to_newick(self):
        return self.root._to_newick() + ";"


def find_node_by_name(tree: "Tree", name: str) -> bool:
    """Returns true if a node with name is in the tree"""
    return name in tree.root


def tree_from_newick_format(tree_string: str) -> Tree:
    """Parse a Newick format string and return a Tree object.

    Uses DendroPy for robust parsing with scientific notation support,
    then converts to SIMO's internal Tree/Node structure.
    """
    # Maintain SIMO's strict semicolon requirement
    if not tree_string.endswith(";"):
        raise ValueError("Newick string must end with a semicolon")

    # Maintain SIMO's strict validation rules
    if tree_string.count("(") != tree_string.count(")"):
        raise ValueError("Unbalanced parentheses in Newick string")

    if tree_string.count(";") != 1:
        raise ValueError("Newick string must end with a single semicolon")

    # Check for invalid characters (allowing scientific notation and quoted labels)
    if re.search(r"[^A-Za-z0-9\(\),:;\.\s_+\-eE']", tree_string):
        raise ValueError("Invalid characters in Newick string")

    try:
        # Parse with DendroPy (handles scientific notation natively)
        dendro_tree = dendropy.Tree.get(
            data=tree_string,
            schema="newick",
            preserve_underscores=True,
            suppress_edge_lengths=False,
        )
    except Exception as e:
        # Map to SIMO's expected ValueError
        raise ValueError(f"Invalid Newick format: {e}") from e

    # Convert DendroPy tree to SIMO Tree structure
    simo_root = _convert_dendropy_node_to_simo(dendro_tree.seed_node)

    # Validate root node (SIMO requirement: root cannot have distance)
    if simo_root.distance_to_parent != 0.0:
        raise ValueError("Root node cannot have a distance value")

    return Tree(simo_root)


def _convert_dendropy_node_to_simo(dendro_node) -> Node:
    """Recursively convert DendroPy Node to SIMO Node.

    Maps:
    - dendro_node.taxon.label or dendro_node.label -> simo_node.name
    - dendro_node.edge.length -> simo_node.distance_to_parent
    - dendro_node.child_nodes() -> simo_node.children
    """
    # Extract node name (taxon label for leaves, node label for internal nodes)
    node_name = ""
    if dendro_node.taxon is not None:
        node_name = dendro_node.taxon.label or ""
    elif dendro_node.label is not None:
        node_name = dendro_node.label

    # Create SIMO node
    simo_node = Node(node_name)

    # Extract edge length (DendroPy: edge.length; SIMO: distance_to_parent)
    if dendro_node.edge and dendro_node.edge.length is not None:
        simo_node.distance_to_parent = float(dendro_node.edge.length)
    else:
        simo_node.distance_to_parent = 0.0

    # Recursively convert children
    for dendro_child in dendro_node.child_node_iter():
        simo_child = _convert_dendropy_node_to_simo(dendro_child)
        simo_node.add_child(simo_child, simo_child.distance_to_parent)

    if simo_node.is_leaf() and not simo_node.name:
        raise ValueError(
            "Empty leaf name in Newick string; all leaves must have names"
        )

    return simo_node

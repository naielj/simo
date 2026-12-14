import pytest
from simo.tree import tree_from_newick_format, Tree, Node, find_node_by_name
from simo.sequence import SuperSequence


class TestNode:
    """Test cases for the Node class"""

    def test_init_default(self):
        """Test creating a node with default parameters"""
        node = Node()
        assert node.name == ""
        assert node.sequence is None
        assert node.children == []
        assert node.parent is None
        assert node.distance_to_parent == 0.0

    def test_init_with_name(self):
        """Test creating a node with a name"""
        node = Node("TestNode")
        assert node.name == "TestNode"
        assert node.sequence is None
        assert node.children == []
        assert node.parent is None
        assert node.distance_to_parent == 0.0

    def test_init_with_sequence(self):
        """Test creating a node with a sequence"""
        sequence = SuperSequence.create_numeric(5)
        node = Node("TestNode", sequence)
        assert node.name == "TestNode"
        assert node.sequence == sequence
        assert node.children == []
        assert node.parent is None
        assert node.distance_to_parent == 0.0

    def test_add_child(self):
        """Test adding a child node"""
        parent = Node("Parent")
        child = Node("Child")
        parent.add_child(child, 0.5)
        
        assert len(parent.children) == 1
        assert parent.children[0] == child
        assert child.parent == parent
        assert child.distance_to_parent == 0.5

    def test_add_child_default_distance(self):
        """Test adding a child with default distance"""
        parent = Node("Parent")
        child = Node("Child")
        parent.add_child(child)
        
        assert child.distance_to_parent == 0.0

    def test_add_child_self_reference(self):
        """Test that a node cannot be added as a child to itself"""
        node = Node("SelfRef")
        with pytest.raises(ValueError, match="A node cannot be added as a child to itself"):
            node.add_child(node)

    def test_add_multiple_children(self):
        """Test adding multiple children"""
        parent = Node("Parent")
        child1 = Node("Child1")
        child2 = Node("Child2")
        child3 = Node("Child3")
        
        parent.add_child(child1, 0.1)
        parent.add_child(child2, 0.2)
        parent.add_child(child3, 0.3)
        
        assert len(parent.children) == 3
        assert all(child.parent == parent for child in parent.children)
        assert parent.children[0].distance_to_parent == 0.1
        assert parent.children[1].distance_to_parent == 0.2
        assert parent.children[2].distance_to_parent == 0.3

    def test_is_root(self):
        """Test is_root method"""
        root = Node("Root")
        child = Node("Child")
        root.add_child(child)
        
        assert root.is_root() is True
        assert child.is_root() is False

    def test_is_leaf(self):
        """Test is_leaf method"""
        root = Node("Root")
        child = Node("Child")
        root.add_child(child)
        
        assert root.is_leaf() is False
        assert child.is_leaf() is True

    def test_str_leaf_node(self):
        """Test string representation of leaf node"""
        node = Node("LeafNode")
        assert str(node) == "LeafNode\n"

    def test_str_internal_node(self):
        """Test string representation of internal node"""
        parent = Node("Parent")
        child1 = Node("Child1")
        child2 = Node("Child2")
        parent.add_child(child1)
        parent.add_child(child2)
        
        expected = "Parent\nChild1\nChild2\n"
        assert str(parent) == expected

    def test_repr(self):
        """Test repr method"""
        node = Node("TestNode")
        assert repr(node) == "TestNode"

    def test_contains_direct_match(self):
        """Test __contains__ with direct name match"""
        node = Node("TestNode")
        assert "TestNode" in node
        assert "OtherNode" not in node

    def test_contains_child_match(self):
        """Test __contains__ with child name match"""
        parent = Node("Parent")
        child = Node("Child")
        grandchild = Node("Grandchild")
        parent.add_child(child)
        child.add_child(grandchild)
        
        assert "Parent" in parent
        assert "Child" in parent
        assert "Grandchild" in parent
        assert "NonExistent" not in parent

    def test_eq(self):
        """Test __eq__ method"""
        node1 = Node("SameName")
        node2 = Node("SameName")
        node3 = Node("DifferentName")
        
        assert node1 == node2
        assert node1 != node3

    def test_pre_order_single_node(self):
        """Test pre_order traversal with single node"""
        node = Node("Single")
        result = node.pre_order()
        assert result == ["Single"]

    def test_pre_order_with_children(self):
        """Test pre_order traversal with multiple nodes"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        grandchild1 = Node("Grandchild1")
        grandchild2 = Node("Grandchild2")
        
        root.add_child(child1)
        root.add_child(child2)
        child1.add_child(grandchild1)
        child2.add_child(grandchild2)
        
        result = root.pre_order()
        assert result == ["Root", "Child1", "Grandchild1", "Child2", "Grandchild2"]

    def test_pre_order_with_existing_result(self):
        """Test pre_order traversal with existing result list"""
        node = Node("Node")
        existing_result = ["Existing"]
        result = node.pre_order(existing_result)
        assert result == ["Existing", "Node"]

    def test_to_newick_leaf(self):
        """Test _to_newick method for leaf node"""
        leaf = Node("Leaf")
        leaf.distance_to_parent = 0.5
        assert leaf._to_newick() == "Leaf:0.5"

    def test_to_newick_internal_node(self):
        """Test _to_newick method for internal node with parent"""
        root = Node("Root")
        parent = Node("Parent")
        child1 = Node("Child1")
        child2 = Node("Child2")
        
        root.add_child(parent, 0.3)
        parent.add_child(child1, 0.1)
        parent.add_child(child2, 0.2)
        
        result = parent._to_newick()
        expected = "(Child1:0.1,Child2:0.2):0.3"
        assert result == expected

    def test_to_newick_root(self):
        """Test _to_newick method for root node"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        root.add_child(child1, 0.1)
        root.add_child(child2, 0.2)
        
        result = root._to_newick()
        expected = "(Child1:0.1,Child2:0.2)"
        assert result == expected


class TestTree:
    """Test cases for the Tree class"""

    def test_init(self):
        """Test creating a tree with a root node"""
        root = Node("Root")
        tree = Tree(root)
        assert tree.root == root

    def test_contains_node_present(self):
        """Test __contains__ method with present node by name"""
        root = Node("Root")
        child = Node("Child")
        root.add_child(child)
        tree = Tree(root)
        
        # Test using string names which the __contains__ method supports
        assert "Root" in tree.root
        assert "Child" in tree.root

    def test_contains_node_absent(self):
        """Test __contains__ method with absent node by name"""
        root = Node("Root")
        tree = Tree(root)
        
        # Test using string names
        assert "NonExistent" not in tree.root

    def test_str(self):
        """Test string representation of tree contains all node names"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        root.add_child(child1)
        root.add_child(child2)
        tree = Tree(root)

        result = str(tree)
        assert "Root" in result
        assert "Child1" in result
        assert "Child2" in result

    def test_is_empty_false(self):
        """Test is_empty method with non-empty tree"""
        root = Node("Root")
        tree = Tree(root)
        assert tree.is_empty() is False

    def test_is_empty_true(self):
        """Test is_empty method with None root"""
        tree = Tree(Node())
        tree.root = None
        assert tree.is_empty() is True

    def test_pre_order(self):
        """Test pre_order traversal"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        root.add_child(child1)
        root.add_child(child2)
        tree = Tree(root)
        
        result = tree.pre_order()
        assert result == ["Root", "Child1", "Child2"]

    def test_len_single_node(self):
        """Test __len__ method with single node"""
        root = Node("Root")
        tree = Tree(root)
        assert len(tree) == 1

    def test_len_multiple_nodes(self):
        """Test __len__ method with multiple nodes"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        grandchild = Node("Grandchild")
        root.add_child(child1)
        root.add_child(child2)
        child1.add_child(grandchild)
        tree = Tree(root)
        
        assert len(tree) == 4

    def test_len_empty_tree(self):
        """Test __len__ method with empty tree"""
        tree = Tree(Node())
        tree.root = None
        assert len(tree) == 0

    def test_to_newick(self):
        """Test to_newick method"""
        root = Node("Root")
        child1 = Node("Child1")
        child2 = Node("Child2")
        root.add_child(child1, 0.1)
        root.add_child(child2, 0.2)
        tree = Tree(root)
        
        result = tree.to_newick()
        expected = "(Child1:0.1,Child2:0.2);"
        assert result == expected


class TestNewickParsing:
    """Test cases for Newick format parsing"""

    @pytest.mark.parametrize("newick_str", [
        "(A:0.1 ,B:0.2 ,(C:0.3 ,D:0.4):0.5);",
        "(A:0.1, B:0.2, (C:0.3, D:0.4):0.5);",
        "(A:0.1 , B:0.2 , (C:0.3 , D:0.4):0.5);"
    ])
    def test_tree_from_newick_format(self, newick_str):
        """Test parsing valid Newick format strings"""
        tree = tree_from_newick_format(newick_str)

        assert isinstance(tree, Tree)
        assert tree.root.name == ""
        assert len(tree.root.children) == 3

        assert tree.root.children[0].name == "A"
        assert tree.root.children[0].distance_to_parent == 0.1

        assert tree.root.children[1].name == "B"
        assert tree.root.children[1].distance_to_parent == 0.2

        assert tree.root.children[2].name == ""
        assert tree.root.children[2].distance_to_parent == 0.5
        assert len(tree.root.children[2].children) == 2

        assert tree.root.children[2].children[0].name == "C"
        assert tree.root.children[2].children[0].distance_to_parent == 0.3

        assert tree.root.children[2].children[1].name == "D"
        assert tree.root.children[2].children[1].distance_to_parent == 0.4

        assert tree.to_newick() == newick_str.replace(" ", "")

    def test_simple_tree(self):
        """Test parsing simple two-leaf tree"""
        tree = tree_from_newick_format("(A:0.1,B:0.2);")
        assert len(tree.root.children) == 2
        assert tree.root.children[0].name == "A"
        assert tree.root.children[1].name == "B"

    def test_tree_with_internal_names(self):
        """Test parsing tree with internal node names"""
        tree = tree_from_newick_format("(A:0.1,B:0.2)Internal;")
        assert tree.root.name == "Internal"
        assert tree.root.distance_to_parent == 0.0

    def test_tree_without_distances(self):
        """Test parsing tree without distance values"""
        tree = tree_from_newick_format("(A,B);")
        assert tree.root.children[0].name == "A"
        assert tree.root.children[0].distance_to_parent == 0.0
        assert tree.root.children[1].name == "B"
        assert tree.root.children[1].distance_to_parent == 0.0

    def test_complex_tree(self):
        """Test parsing complex nested tree"""
        newick = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);"
        tree = tree_from_newick_format(newick)
        
        assert len(tree.root.children) == 2
        assert len(tree.root.children[0].children) == 2
        assert len(tree.root.children[1].children) == 2
        assert tree.root.children[0].distance_to_parent == 0.3
        assert tree.root.children[1].distance_to_parent == 0.6

    @pytest.mark.parametrize("invalid_newick_str", [
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5",  # Missing closing parenthesis
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5));",  # Extra closing parenthesis
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5;)",  # Misplaced semicolon
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5):0.6;",  # Extra distance at root
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5),;",  # Extra comma
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5):;",  # Missing distance value
        "(A:0.1,B:0.2,(C:0.3,D:0.4):abc);",  # Non-numeric distance value
        "A:0.1,B:0.2,(C:0.3,D:0.4):0.5;",  # Missing opening parenthesis
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5);;",  # Extra semicolon
        "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5)",  # Missing semicolon
    ])
    def test_tree_from_newick_format_invalid(self, invalid_newick_str):
        """Test parsing invalid Newick format strings"""
        with pytest.raises(ValueError):
            tree_from_newick_format(invalid_newick_str)

    def test_invalid_characters(self):
        """Test Newick string with invalid characters"""
        with pytest.raises(ValueError, match="Invalid characters in Newick string"):
            tree_from_newick_format("(A:0.1,B@:0.2);")

    def test_unbalanced_parentheses(self):
        """Test Newick string with unbalanced parentheses"""
        with pytest.raises(ValueError, match="Unbalanced parentheses in Newick string"):
            tree_from_newick_format("((A:0.1,B:0.2);")

    def test_multiple_semicolons(self):
        """Test Newick string with multiple semicolons"""
        with pytest.raises(ValueError, match="Newick string must end with a single semicolon"):
            tree_from_newick_format("(A:0.1,B:0.2);;")

    def test_comma_at_root(self):
        """Test Newick string with comma at root level"""
        with pytest.raises(ValueError):
            tree_from_newick_format("A:0.1,B:0.2;")

    def test_whitespace_handling(self):
        """Test Newick string with various whitespace"""
        tree = tree_from_newick_format("(A:0.1,B:0.2);")
        assert tree.root.children[0].name == "A"
        assert tree.root.children[0].distance_to_parent == 0.1

    def test_quoted_taxa_with_spaces(self):
        """Test Newick string with quoted taxa names containing spaces."""
        tree = tree_from_newick_format("('Species A':0.1,'Species B':0.2);")
        assert tree.root.children[0].name == "Species A"
        assert tree.root.children[1].name == "Species B"
        assert tree.root.children[0].distance_to_parent == 0.1
        assert tree.root.children[1].distance_to_parent == 0.2

    def test_quoted_taxa_mixed(self):
        """Test Newick string mixing quoted and unquoted taxa."""
        tree = tree_from_newick_format("('Homo sapiens':0.1,Outgroup:0.2);")
        assert tree.root.children[0].name == "Homo sapiens"
        assert tree.root.children[1].name == "Outgroup"

    def test_quoted_taxa_nested(self):
        """Test nested tree with quoted taxa names."""
        tree = tree_from_newick_format("(('A 1':0.1,'A 2':0.2):0.3,B:0.4);")
        internal = tree.root.children[0]
        assert internal.children[0].name == "A 1"
        assert internal.children[1].name == "A 2"
        assert internal.distance_to_parent == 0.3

    @pytest.mark.parametrize(
        "newick_str,expected_a,expected_b",
        [
            ("(A:2.23863e-05,B:1E-3);", 2.23863e-05, 1e-3),
            ("(A:1e+01,B:2.5e+0);", 10.0, 2.5),
            ("(A:1.5E-10,B:3.2E+05);", 1.5e-10, 3.2e+05),
        ],
    )
    def test_scientific_notation_branch_lengths(
        self, newick_str: str, expected_a: float, expected_b: float
    ) -> None:
        """Test parsing Newick with scientific notation (T3 benchmark format)."""
        tree = tree_from_newick_format(newick_str)
        assert tree.root.children[0].distance_to_parent == pytest.approx(expected_a)
        assert tree.root.children[1].distance_to_parent == pytest.approx(expected_b)


class TestEmptyLeafNameValidation:
    """Test that tree parser rejects empty leaf names."""

    @pytest.mark.parametrize(
        "newick_str,description",
        [
            ("(,B:0.2);", "first leaf unnamed"),
            ("(,);", "both leaves unnamed"),
            ("(,:0.1);", "unnamed leaf with branch length"),
            ("((,B:0.1):0.3,C:0.2);", "unnamed leaf nested in subtree"),
        ],
    )
    def test_empty_leaf_name_rejected(self, newick_str: str, description: str) -> None:
        """Newick strings with empty leaf names must raise ValueError."""
        with pytest.raises(ValueError, match="[Ee]mpty leaf name"):
            tree_from_newick_format(newick_str)

    def test_unnamed_internal_nodes_still_allowed(self) -> None:
        """Internal nodes without names are valid and must parse correctly."""
        tree = tree_from_newick_format("(A:0.1,B:0.2):0.0;")
        assert tree.root.name == ""
        assert tree.root.children[0].name == "A"
        assert tree.root.children[1].name == "B"

    def test_named_leaves_still_parse(self) -> None:
        """Fully named trees must continue to parse without error."""
        tree = tree_from_newick_format("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);")
        assert tree.root.children[0].children[0].name == "A"
        assert tree.root.children[1].children[1].name == "D"


class TestFindNodeByName:
    """Test cases for find_node_by_name function"""

    def test_find_existing_node(self):
        """Test finding an existing node by name using string contains"""
        root = Node("Root")
        child = Node("Child")
        root.add_child(child)
        tree = Tree(root)
        
        # Test using the actual __contains__ behavior with strings
        assert "Root" in tree.root
        assert "Child" in tree.root

    def test_find_nonexistent_node(self):
        """Test finding a non-existent node by name"""
        root = Node("Root")
        tree = Tree(root)
        
        assert "NonExistent" not in tree.root

    def test_find_in_complex_tree(self):
        """Test finding nodes in complex tree by name"""
        tree = tree_from_newick_format("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);")
        
        assert "A" in tree.root
        assert "B" in tree.root
        assert "C" in tree.root
        assert "D" in tree.root
        assert "E" not in tree.root

    def test_find_node_by_name_function(self):
        """Test the find_node_by_name utility function"""
        root = Node("Root")
        child = Node("Child")
        root.add_child(child)
        tree = Tree(root)

        # find_node_by_name should work correctly now that Node.__eq__ is type-safe
        result = find_node_by_name(tree, "Root")
        assert result is True

        result = find_node_by_name(tree, "Child")
        assert result is True

        result = find_node_by_name(tree, "NotFound")
        assert result is False

    def test_node_eq_with_none(self):
        """Test Node.__eq__ handles None without raising AttributeError"""
        node = Node("Test")
        # Should return False, not raise AttributeError
        assert (node == None) is False  # noqa: E711 - intentionally testing __eq__ with None

    def test_node_eq_with_string(self):
        """Test Node.__eq__ handles string comparison without raising AttributeError"""
        node = Node("Test")
        # Should return False, not raise AttributeError
        assert (node == "Test") is False

    def test_node_eq_with_node(self):
        """Test Node.__eq__ works correctly for Node comparisons"""
        node1 = Node("Test")
        node2 = Node("Test")
        node3 = Node("Other")
        assert node1 == node2
        assert not (node1 == node3)


class TestTreeIntegration:
    """Integration tests for Tree and Node classes"""

    def test_tree_modification_after_creation(self):
        """Test modifying tree structure after creation"""
        root = Node("Root")
        tree = Tree(root)
        
        # Add children after tree creation
        child1 = Node("Child1")
        child2 = Node("Child2")
        root.add_child(child1, 0.1)
        root.add_child(child2, 0.2)
        
        assert len(tree) == 3
        assert tree.pre_order() == ["Root", "Child1", "Child2"]

    def test_roundtrip_newick_parsing(self):
        """Test parsing Newick and converting back"""
        original = "(A:0.1,B:0.2,(C:0.3,D:0.4):0.5);"
        tree = tree_from_newick_format(original)
        roundtrip = tree.to_newick()
        
        assert roundtrip == original

    def test_tree_with_sequences(self):
        """Test tree nodes with sequences attached"""
        root = Node("Root", SuperSequence.create_numeric(10))
        child1 = Node("Child1", SuperSequence.create_numeric(5))
        child2 = Node("Child2", SuperSequence.create_numeric(8))
        
        root.add_child(child1, 0.1)
        root.add_child(child2, 0.2)
        tree = Tree(root)
        
        assert len(tree.root.sequence) == 10
        assert len(tree.root.children[0].sequence) == 5
        assert len(tree.root.children[1].sequence) == 8

    def test_deep_tree_structure(self):
        """Test deep tree structure operations"""
        root = Node("Root")
        current = root
        
        # Create a deep tree (10 levels)
        for i in range(10):
            child = Node(f"Level{i}")
            current.add_child(child, 0.1 * (i + 1))
            current = child
        
        tree = Tree(root)
        assert len(tree) == 11
        
        # Check pre-order traversal
        expected_names = ["Root"] + [f"Level{i}" for i in range(10)]
        assert tree.pre_order() == expected_names
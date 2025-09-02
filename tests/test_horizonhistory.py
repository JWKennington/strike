"""Tests for strike.stats.horizonhistory module"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from strike.stats.horizonhistory import HorizonHistories, NearestLeafTree


class TestNearestLeafTree:
    """Test cases for NearestLeafTree class"""

    def test_init_empty(self):
        """Test initialization with no items"""
        tree = NearestLeafTree()
        assert not tree
        assert len(tree) == 0

    def test_init_with_items(self):
        """Test initialization with items"""
        items = [(100.0, 120.0), (104.0, 100.0), (102.0, 110.0)]
        tree = NearestLeafTree(items)
        assert bool(tree)
        assert len(tree) == 3
        assert tree[100.0] == 120.0
        assert tree[104.0] == 100.0
        assert tree[102.0] == 110.0

    def test_init_invalid_items(self):
        """Test initialization with invalid items raises ValueError"""

        # Test line: if any(len(item) != 2 for item in self.tree):
        # Test line: raise ValueError("items must be sequence of two-element sequences")

        # Test with items that have wrong number of elements
        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([(100.0,)])  # Single element tuple

        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([(100.0, 120.0, 130.0)])  # Three element tuple

        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([tuple()])  # Empty tuple

        # Test with mixed valid and invalid items
        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree(
                [(100.0, 120.0), (102.0,), (104.0, 100.0)]
            )  # One invalid item

        # Test with lists instead of tuples (should still work as they have len() == 2)
        tree = NearestLeafTree([[100.0, 120.0], [102.0, 110.0]])
        assert len(tree) == 2
        assert tree[100.0] == 120.0

        # Test with invalid list lengths
        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([[100.0], [102.0, 110.0]])  # One invalid list

        # Test with nested sequences of wrong length
        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([range(3), range(2)])  # range(3) has length 3

        # Test edge case: empty items list should work
        tree_empty = NearestLeafTree([])
        assert len(tree_empty) == 0

        # Test edge case: single valid item
        tree_single = NearestLeafTree([(100.0, 120.0)])
        assert len(tree_single) == 1
        assert tree_single[100.0] == 120.0

    def test_init_item_conversion_and_sorting(self):
        """Test that items are properly converted to tuples and sorted"""

        # Test that the validation happens after conversion to tuples
        # Lines 104-106: self.tree = list(map(tuple, items)); if any(len(item) != 2 ...)

        # Items should be converted to tuples and sorted
        items = [(104.0, 100.0), (100.0, 120.0), (102.0, 110.0)]
        tree = NearestLeafTree(items)

        # Verify items were sorted by key
        assert tree.tree[0] == (100.0, 120.0)
        assert tree.tree[1] == (102.0, 110.0)
        assert tree.tree[2] == (104.0, 100.0)

        # Test with various sequence types that should be converted to tuples
        tree_lists = NearestLeafTree([[100.0, 120.0], [102.0, 110.0]])
        assert all(isinstance(item, tuple) for item in tree_lists.tree)

        # Test that validation catches items with wrong length after tuple conversion
        class FakeSequence:
            def __iter__(self):
                return iter([1, 2, 3])  # Will become 3-element tuple

        with pytest.raises(
            ValueError, match="items must be sequence of two-element sequences"
        ):
            NearestLeafTree([FakeSequence()])

        # Test that items parameter creates a stable copy
        original_items = [(100.0, 120.0), (102.0, 110.0)]
        tree = NearestLeafTree(original_items)

        # Modifying original shouldn't affect tree
        original_items.append((104.0, 100.0))
        assert len(tree) == 2  # Tree should still have 2 items

        # Test with generator (should be consumed into list)
        def item_generator():
            yield (100.0, 120.0)
            yield (102.0, 110.0)

        tree_gen = NearestLeafTree(item_generator())
        assert len(tree_gen) == 2
        assert tree_gen[100.0] == 120.0

    def test_setitem_getitem(self):
        """Test setting and getting items"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        assert tree[100.0] == 120.0
        assert bool(tree)

    def test_setitem_slice_assignment(self):
        """Test slice assignment in __setitem__ method"""

        # Test lines 126-151: slice assignment logic
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[104.0] = 100.0
        tree[102.0] = 110.0

        # Test line 133: if x.step is not None: raise ValueError
        with pytest.raises(ValueError, match="step not supported"):
            tree[100.0:104.0:2.0] = 150.0

        # Test lines 134-137: handling x.start is None
        tree[100.0] = 120.0
        tree[110.0] = 130.0
        tree[:105.0] = (
            200.0  # Should use min(minkey(), stop) = min(100.0, 105.0) = 100.0
        )

        # Verify the slice assignment worked
        assert tree[99.0] == 200.0  # Should be 200.0 from start of range
        assert tree[103.0] == 200.0  # Should be 200.0 within range

        # Test lines 138-141: handling x.stop is None
        tree = NearestLeafTree([(100.0, 120.0), (110.0, 130.0)])
        tree[105.0:] = (
            250.0  # Should use max(maxkey(), start) = max(110.0, 105.0) = 110.0
        )

        assert tree[107.0] == 250.0  # Should be 250.0 within range
        assert tree[115.0] == 250.0  # Should be 250.0 at end of range

        # Test lines 142-143: bounds out of order
        tree = NearestLeafTree([(100.0, 120.0)])
        with pytest.raises(ValueError, match="bounds out of order"):
            tree[110.0:105.0] = 300.0

        # Test lines 144-151: normal slice assignment with start != stop
        tree = NearestLeafTree(
            [(90.0, 90.0), (100.0, 120.0), (110.0, 130.0), (120.0, 140.0)]
        )
        tree[102.0:108.0] = 999.0

        # Should replace entries in range with two entries at start and end
        assert tree[102.0] == 999.0  # At start of range
        assert tree[105.0] == 999.0  # Within range
        assert tree[108.0] == 999.0  # At end of range
        assert tree[109.0] == 130.0  # After range, unchanged

    def test_setitem_slice_edge_cases(self):
        """Test edge cases for slice assignment"""

        # Test empty tree with open-ended slice (lines 135-136, 139-140)
        empty_tree = NearestLeafTree()

        with pytest.raises(
            IndexError, match="open-ended slice not supported with empty tree"
        ):
            empty_tree[:100.0] = 50.0

        with pytest.raises(
            IndexError, match="open-ended slice not supported with empty tree"
        ):
            empty_tree[100.0:] = 50.0

        # Test slice assignment where start == stop (lines 147-151)
        tree = NearestLeafTree([(100.0, 120.0), (110.0, 130.0)])
        tree[105.0:105.0] = 888.0  # Equal bounds

        # Should insert single entry at that point
        assert tree[105.0] == 888.0

        # Test slice that covers entire existing range
        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0), (104.0, 100.0)])
        tree[95.0:109.0] = 777.0

        # Should replace everything in range
        assert tree[95.0] == 777.0
        assert tree[109.0] == 777.0
        assert tree[102.0] == 777.0  # Within range

        # Test slice that partially overlaps existing entries
        tree = NearestLeafTree([(100.0, 120.0), (110.0, 130.0), (120.0, 140.0)])
        tree[105.0:115.0] = 555.0

        assert tree[105.0] == 555.0
        assert tree[115.0] == 555.0
        assert tree[110.0] == 555.0  # Should be overwritten
        assert tree[100.0] == 120.0  # Before range, unchanged
        assert tree[120.0] == 140.0  # After range, unchanged

    def test_setitem_slice_bisect_operations(self):
        """Test the bisect operations in slice assignment"""

        # Test lines 144-145: bisect_left and bisect_right operations
        tree = NearestLeafTree(
            [(100.0, 100.0), (110.0, 110.0), (120.0, 120.0), (130.0, 130.0)]
        )

        # Test exact boundary matches
        tree[110.0:120.0] = 999.0

        # Should replace the entries at 110.0 and any between 110.0 and 120.0
        assert tree[110.0] == 999.0
        assert tree[120.0] == 999.0
        assert tree[115.0] == 999.0  # Within range
        assert tree[100.0] == 100.0  # Before range
        assert tree[130.0] == 130.0  # After range

        # Test with floating point precision
        tree = NearestLeafTree([(100.1, 100.0), (100.2, 110.0), (100.3, 120.0)])
        tree[100.15:100.25] = 888.0

        assert tree[100.15] == 888.0
        assert tree[100.25] == 888.0
        assert tree[100.2] == 888.0  # Should be overwritten

    def test_setitem_slice_with_none_bounds_valid_tree(self):
        """Test slice assignment with None bounds on non-empty tree"""

        # Test lines 134-137: x.start is None with non-empty tree
        tree = NearestLeafTree([(100.0, 100.0), (110.0, 110.0), (120.0, 120.0)])
        tree[:115.0] = 200.0

        # Should use min(minkey(), stop) = min(100.0, 115.0) = 100.0 as start
        assert tree[100.0] == 200.0
        assert tree[115.0] == 200.0
        assert tree[105.0] == 200.0  # Within range
        assert tree[120.0] == 120.0  # After range, unchanged

        # Test lines 138-141: x.stop is None with non-empty tree
        tree = NearestLeafTree([(100.0, 100.0), (110.0, 110.0), (120.0, 120.0)])
        tree[105.0:] = 300.0

        # Should use max(maxkey(), start) = max(120.0, 105.0) = 120.0 as stop
        assert tree[105.0] == 300.0
        assert tree[120.0] == 300.0
        assert tree[115.0] == 300.0  # Within range
        assert tree[100.0] == 100.0  # Before range, unchanged

    def test_getitem_nearest_leaf(self):
        """Test that getitem returns nearest leaf value"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[104.0] = 100.0
        tree[102.0] = 110.0

        # Test nearest neighbor lookup
        assert tree[90.0] == 120.0  # Nearest to 100
        assert tree[100.999] == 120.0  # Nearest to 100
        assert tree[101.001] == 110.0  # Nearest to 102
        assert tree[200.0] == 100.0  # Nearest to 104

    def test_getitem_empty_tree(self):
        """Test that getitem raises KeyError on empty tree"""
        tree = NearestLeafTree()
        with pytest.raises(KeyError):
            tree[100.0]

    def test_getitem_slice_not_supported(self):
        """Test that __getitem__ raises ValueError for slice access"""

        # Test lines 162-163: if isinstance(x, slice): raise ValueError("slices
        # not supported")
        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0), (104.0, 100.0)])

        # Test various slice types
        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[100.0:104.0]  # Normal slice

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[100.0:]  # Open-ended slice (start only)

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[:104.0]  # Open-ended slice (stop only)

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[:]  # Full slice

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[100.0:104.0:2.0]  # Slice with step

        # Test slice with None values
        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[slice(None, 104.0)]

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[slice(100.0, None)]

        with pytest.raises(ValueError, match="slices not supported"):
            _ = tree[slice(None, None)]

    def test_delitem(self):
        """Test deleting items"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[104.0] = 100.0
        tree[102.0] = 110.0

        del tree[104.0]
        assert len(tree) == 2
        assert tree[200.0] == 110.0  # Now nearest to 102

    def test_delitem_nonexistent(self):
        """Test deleting nonexistent item raises IndexError"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        with pytest.raises(IndexError):
            del tree[999.0]

    def test_delitem_empty_tree(self):
        """Test deleting from empty tree raises IndexError"""
        tree = NearestLeafTree()
        with pytest.raises(IndexError):
            del tree[100.0]

    def test_delitem_slice(self):
        """Test slice deletion"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0
        tree[104.0] = 100.0

        # Delete slice
        del tree[101.0:103.0]
        assert len(tree) == 2
        assert 100.0 in tree
        assert 104.0 in tree
        assert 102.0 not in tree

    def test_delitem_slice_empty_range(self):
        """Test slice deletion with empty range"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0

        # Delete empty range (no-op)
        del tree[103.0:103.0]
        assert len(tree) == 2

    def test_delitem_slice_all(self):
        """Test deleting all items with slice"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0
        tree[104.0] = 100.0

        del tree[:]
        assert len(tree) == 0
        assert not tree

    def test_delitem_slice_empty_tree_noop(self):
        """Test slice deletion on empty tree performs no-op"""

        # Test lines 195-197: if not self.tree: # no-op return
        empty_tree = NearestLeafTree()

        # Test slice with x.start is None - should be no-op on empty tree
        del empty_tree[:100.0]  # This should not raise an error, just return
        assert len(empty_tree) == 0  # Should still be empty

        # Test slice with x.stop is None - should be no-op on empty tree
        del empty_tree[100.0:]  # This should not raise an error, just return
        assert len(empty_tree) == 0  # Should still be empty

        # Test slice with both bounds - should be no-op on empty tree
        del empty_tree[100.0:200.0]  # This should not raise an error, just return
        assert len(empty_tree) == 0  # Should still be empty

        # Test full slice on empty tree - should be no-op
        del empty_tree[:]  # This should not raise an error, just return
        assert len(empty_tree) == 0  # Should still be empty

        # Verify tree is still functional after no-ops
        empty_tree[100.0] = 120.0
        assert len(empty_tree) == 1
        assert empty_tree[100.0] == 120.0

        # Test that the no-op paths are specifically for slice operations on empty trees
        # (not for non-slice operations, which should still raise IndexError)
        empty_tree2 = NearestLeafTree()
        with pytest.raises(IndexError):
            del empty_tree2[100.0]  # Non-slice deletion should still raise IndexError

        # Test various slice combinations on empty tree to ensure they all no-op
        empty_tree3 = NearestLeafTree()

        # All of these should be no-ops and not raise errors
        del empty_tree3[0.0:10.0]
        del empty_tree3[-10.0:10.0]
        del empty_tree3[100.0:100.0]  # Equal bounds
        del empty_tree3[
            10.0:0.0
        ]  # Reversed bounds (handled elsewhere, but should reach no-op)

        assert len(empty_tree3) == 0  # Should still be empty after all operations

    def test_delitem_slice_start_none_nonempty_tree(self):
        """Test slice deletion with x.start is None on non-empty tree"""

        # Test line 198: x = slice(self.minkey(), x.stop)
        tree = NearestLeafTree([(100.0, 120.0), (110.0, 130.0), (120.0, 140.0)])

        # Test deletion with x.start is None - should use self.minkey() as start
        del tree[:115.0]  # Should delete from minkey()=100.0 to 115.0

        # Should have deleted entries from 100.0 up to 115.0
        # Only the entry at 120.0 should remain
        assert len(tree) == 1
        assert 120.0 in tree
        assert 100.0 not in tree
        assert 110.0 not in tree
        assert tree[120.0] == 140.0

        # Test another case with different stop value
        tree2 = NearestLeafTree(
            [(95.0, 95.0), (100.0, 120.0), (105.0, 125.0), (110.0, 130.0)]
        )

        # Delete from start (minkey()=95.0) to 102.0
        del tree2[:102.0]

        # Should delete 95.0 and 100.0, keep 105.0 and 110.0
        assert len(tree2) == 2
        assert 95.0 not in tree2
        assert 100.0 not in tree2
        assert 105.0 in tree2
        assert 110.0 in tree2

        # Test edge case where stop equals minkey
        tree3 = NearestLeafTree([(100.0, 120.0), (110.0, 130.0), (120.0, 140.0)])

        # Delete from start to exactly minkey (should be no-op since start == stop)
        del tree3[:100.0]

        assert len(tree3) == 2
        assert 110.0 in tree3
        assert 120.0 in tree3

        # Test where stop is beyond maxkey
        tree4 = NearestLeafTree([(100.0, 120.0), (110.0, 130.0), (120.0, 140.0)])

        # Delete from start to beyond end
        del tree4[:150.0]

        # Should delete everything
        assert len(tree4) == 0

    def test_delitem_nonexistent_key_raises_indexerror(self):
        """Test that deleting non-existent key raises IndexError"""

        # Test lines 214-215: if self.tree[lo][0] != x: raise IndexError(x)
        tree = NearestLeafTree([(100.0, 120.0), (110.0, 130.0), (120.0, 140.0)])

        # Test deleting a key that doesn't exist but falls between existing keys
        with pytest.raises(IndexError, match="105.0"):
            del tree[105.0]  # Between 100.0 and 110.0

        # Test deleting a key that's before all existing keys
        with pytest.raises(IndexError, match="90.0"):
            del tree[90.0]  # Before 100.0

        # Test deleting a key that's very close to an existing key but not equal
        with pytest.raises(IndexError, match="100.001"):
            del tree[100.001]  # Very close to 100.0 but not equal

        # Verify that existing keys can still be deleted successfully
        del tree[110.0]  # This should work
        assert len(tree) == 2
        assert 110.0 not in tree

        # Test deleting from tree with single element
        single_tree = NearestLeafTree([(100.0, 120.0)])

        with pytest.raises(IndexError, match="99.0"):
            del single_tree[99.0]

        # But the actual key should work
        del single_tree[100.0]
        assert len(single_tree) == 0

    def test_contains(self):
        """Test __contains__ method"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0

        assert 100.0 in tree
        assert 102.0 in tree
        assert 101.0 not in tree
        assert 999.0 not in tree

    def test_keys_values_items(self):
        """Test keys, values, and items methods"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0

        keys = tree.keys()
        values = tree.values()
        items = tree.items()

        assert sorted(keys) == [100.0, 102.0]
        assert sorted(values) == [110.0, 120.0]
        assert sorted(items) == [(100.0, 120.0), (102.0, 110.0)]

    def test_min_max_keys_values(self):
        """Test min/max key and value methods"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[104.0] = 100.0
        tree[102.0] = 110.0

        assert tree.minkey() == 100.0
        assert tree.maxkey() == 104.0
        assert tree.min() == 100.0  # minimum value
        assert tree.max() == 120.0  # maximum value

    def test_min_max_empty_tree(self):
        """Test min/max methods on empty tree"""
        tree = NearestLeafTree()
        with pytest.raises(ValueError):
            tree.minkey()
        with pytest.raises(ValueError):
            tree.maxkey()
        with pytest.raises(ValueError):
            tree.min()
        with pytest.raises(ValueError):
            tree.max()

    def test_iadd(self):
        """Test in-place addition of trees"""
        tree1 = NearestLeafTree()
        tree1[100.0] = 120.0
        tree1[102.0] = 110.0

        tree2 = NearestLeafTree()
        tree2[104.0] = 100.0
        tree2[106.0] = 90.0

        tree1 += tree2
        assert len(tree1) == 4
        assert tree1[104.0] == 100.0
        assert tree1[106.0] == 90.0

    def test_repr(self):
        """Test string representation"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        repr_str = repr(tree)
        assert "NearestLeafTree" in repr_str
        assert "100" in repr_str
        assert "120" in repr_str

    def test_functional_integral_constant(self):
        """Test functional integral with constant function"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[1.0] = 10.0
        tree[2.0] = 10.0

        # Integral of constant function 10 over [0, 2] should be 20
        result = tree.functional_integral((0.0, 2.0))
        assert result == pytest.approx(20.0)

    def test_functional_integral_with_weight(self):
        """Test functional integral with weight function"""
        tree = NearestLeafTree()
        tree[0.0] = 2.0
        tree[1.0] = 2.0

        # Integral with weight function w(f) = f^2
        # f(x) = 2.0 for all x, so w(f(x)) = w(2.0) = 4.0
        # Integral of 4.0 from 0 to 1 = 4.0
        result = tree.functional_integral((0.0, 1.0), w=lambda f: f**2)
        assert result == pytest.approx(4.0)

    def test_functional_integral_empty_range(self):
        """Test functional integral with empty range"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0

        result = tree.functional_integral((1.0, 1.0))
        assert result == 0.0

    def test_functional_integral_index_adjustment(self):
        """Test functional_integral method index adjustment logic"""

        # Test lines 338-339: if i > 0: i -= 1
        # This logic ensures we capture the value at or before the left bound

        # Create a tree where the integration bounds don't align with existing keys
        tree = NearestLeafTree(
            [
                (100.0, 10.0),  # Before integration range
                (150.0, 20.0),  # Within integration range
                (200.0, 30.0),  # After integration range
                (250.0, 40.0),  # Well after integration range
            ]
        )

        # Test case where lo falls between existing keys
        # Integration from 120.0 to 180.0
        # bisect_right will find i=1 (pointing to 150.0)
        # Since i > 0, it should be decremented to i=0 to include the value at 100.0
        result = tree.functional_integral((120.0, 180.0))

        # The integration should use:
        # - Value 10.0 from 120.0 to 125.0 (5 units)
        # - Value 20.0 from 125.0 to 175.0 (50 units)
        # - Value 30.0 from 175.0 to 180.0 (5 units)
        # Total: 10.0 * 5 + 20.0 * 50 + 30.0 * 5 = 50 + 1000 + 150 = 1200
        expected = 10.0 * 5 + 20.0 * 50 + 30.0 * 5
        assert result == pytest.approx(expected)

        # Test case where lo is exactly at a key boundary
        # Integration from 150.0 to 180.0
        # bisect_right will find i=2 (pointing to 200.0)
        # Since i > 0, it should be decremented to i=1 to include value at 150.0
        result2 = tree.functional_integral((150.0, 180.0))

        # Should use value 20.0 from 150.0 to 175.0 (25 units)
        # Should use value 30.0 from 175.0 to 180.0 (5 units)
        expected2 = 20.0 * 25 + 30.0 * 5
        assert result2 == pytest.approx(expected2)

        # Test case where lo is before the first key
        # Integration from 50.0 to 120.0
        # bisect_right will find i=0 (pointing to 100.0)
        # Since i == 0, no decrement occurs
        result3 = tree.functional_integral((50.0, 120.0))

        # Should use value 10.0 (from tree[50.0] which returns nearest value)
        # from 50.0 to 120.0 (70 units)
        expected3 = 10.0 * 70
        assert result3 == pytest.approx(expected3)

    def test_weighted_mean(self):
        """Test weighted mean calculation"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[1.0] = 20.0

        # Simple mean over [0, 1] should be 15 (average of 10 and 20)
        result = tree.weighted_mean((0.0, 1.0))
        assert result == pytest.approx(15.0)

    def test_weighted_mean_with_weight(self):
        """Test weighted mean with weight function"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[2.0] = 20.0

        # With weight function that gives more weight to higher values
        result = tree.weighted_mean((0.0, 2.0), weight=lambda y: y)
        # This should be closer to 20 than 15
        assert result > 15.0

    def test_weighted_mean_zero_denominator(self):
        """Test weighted mean with zero denominator"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0

        # Weight function that always returns 0
        # Both numerator and denominator are 0, so should return 0.0
        result = tree.weighted_mean((0.0, 1.0), weight=lambda y: 0.0)
        assert result == 0.0

    def test_to_xml(self):
        """Test XML serialization"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0

        xml_element = tree.to_xml("H1")
        assert xml_element.tagName == "Array"
        assert xml_element.getAttribute("Name") == "H1:nearestleaftree:array"
        assert xml_element.getAttribute("Type") == "real_8"

    @mock.patch("strike.stats.horizonhistory.ligolw_array.Array.get_array")
    def test_from_xml(self, mock_get_array):
        """Test XML deserialization"""
        # Mock the array object with the expected structure
        # Each row should be (key, value) pair
        mock_array_obj = mock.Mock()
        mock_array_obj.array = np.array([[100.0, 120.0], [102.0, 110.0]])
        mock_get_array.return_value = mock_array_obj

        # Create a mock XML element
        mock_xml = mock.Mock()

        tree = NearestLeafTree.from_xml(mock_xml, "H1")

        assert len(tree) == 2
        assert tree[100.0] == 120.0
        assert tree[102.0] == 110.0
        mock_get_array.assert_called_once_with(mock_xml, "H1:nearestleaftree")

    def test_functional_integral_swapped_bounds(self):
        """Test functional integral with swapped bounds"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[2.0] = 10.0

        # Integral from 2 to 0 should be negative of integral from 0 to 2
        result = tree.functional_integral((2.0, 0.0))
        assert result == pytest.approx(-20.0)

    def test_functional_integral_empty_tree(self):
        """Test functional integral on empty tree raises ValueError"""
        tree = NearestLeafTree()
        with pytest.raises(ValueError, match="empty tree"):
            tree.functional_integral((0.0, 1.0))

    def test_functional_integral_equal_bounds(self):
        """Test functional integral with equal bounds"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0

        # Equal bounds should return 0 for finite function values
        result = tree.functional_integral((1.0, 1.0))
        assert result == 0.0

    def test_weighted_mean_equal_bounds(self):
        """Test weighted mean with equal bounds"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[1.0] = 20.0

        # Equal bounds should return the function value at that point
        result = tree.weighted_mean((0.5, 0.5))
        assert result == tree[0.5]  # Should be 10.0 (nearest to 0.0)

    def test_weighted_mean_swapped_bounds(self):
        """Test weighted mean with swapped bounds"""
        tree = NearestLeafTree()
        tree[0.0] = 10.0
        tree[2.0] = 20.0

        # Swapped bounds should give same result
        result1 = tree.weighted_mean((0.0, 2.0))
        result2 = tree.weighted_mean((2.0, 0.0))
        assert result1 == pytest.approx(result2)

    def test_weighted_mean_empty_tree(self):
        """Test weighted mean on empty tree raises ValueError"""
        tree = NearestLeafTree()
        with pytest.raises(ValueError, match="empty tree"):
            tree.weighted_mean((0.0, 1.0))

    def test_delitem_slice_with_step(self):
        """Test slice deletion with step raises ValueError"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0

        with pytest.raises(ValueError):
            del tree[0.0:10.0:2.0]

    def test_delitem_slice_none_bounds(self):
        """Test slice deletion with None bounds"""
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        tree[102.0] = 110.0
        tree[104.0] = 100.0

        # Delete everything from start to 103
        del tree[:103.0]
        assert len(tree) == 1
        assert 104.0 in tree

        # Delete everything from 103 to end
        tree[102.0] = 110.0  # Add back
        del tree[103.0:]
        assert len(tree) == 1
        assert 102.0 in tree


class TestHorizonHistories:
    """Test cases for HorizonHistories class"""

    def test_init(self):
        """Test initialization"""
        histories = HorizonHistories()
        assert isinstance(histories, dict)
        assert len(histories) == 0

    def test_copy(self):
        """Test copy method"""
        histories = HorizonHistories()
        tree = NearestLeafTree()
        tree[100.0] = 120.0
        histories["H1"] = tree

        copied = histories.copy()
        assert isinstance(copied, HorizonHistories)
        assert len(copied) == 1
        assert "H1" in copied
        assert copied["H1"] is not histories["H1"]  # Should be deep copy

    def test_iadd(self):
        """Test in-place addition"""
        histories1 = HorizonHistories()
        tree1 = NearestLeafTree()
        tree1[100.0] = 120.0
        histories1["H1"] = tree1

        histories2 = HorizonHistories()
        tree2 = NearestLeafTree()
        tree2[102.0] = 110.0
        histories2["H1"] = tree2

        tree3 = NearestLeafTree()
        tree3[104.0] = 100.0
        histories2["L1"] = tree3

        histories1 += histories2

        # Should have both H1 and L1
        assert "H1" in histories1
        assert "L1" in histories1

        # H1 should have combined data
        assert len(histories1["H1"]) == 2
        assert histories1["H1"][100.0] == 120.0
        assert histories1["H1"][102.0] == 110.0

        # L1 should be copied
        assert len(histories1["L1"]) == 1
        assert histories1["L1"][104.0] == 100.0

    def test_minkey(self):
        """Test minkey method"""
        histories = HorizonHistories()

        tree1 = NearestLeafTree()
        tree1[100.0] = 120.0
        tree1[105.0] = 125.0
        histories["H1"] = tree1

        tree2 = NearestLeafTree()
        tree2[102.0] = 110.0
        tree2[98.0] = 115.0  # This is the minimum
        histories["L1"] = tree2

        assert histories.minkey() == 98.0

    def test_minkey_empty_trees(self):
        """Test minkey with empty trees"""
        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree()
        histories["L1"] = NearestLeafTree()

        with pytest.raises(ValueError, match="empty trees"):
            histories.minkey()

    def test_minkey_no_histories(self):
        """Test minkey with no histories"""
        histories = HorizonHistories()
        with pytest.raises(ValueError, match="empty trees"):
            histories.minkey()

    def test_maxkey(self):
        """Test maxkey method"""
        histories = HorizonHistories()

        tree1 = NearestLeafTree()
        tree1[100.0] = 120.0
        tree1[105.0] = 125.0
        histories["H1"] = tree1

        tree2 = NearestLeafTree()
        tree2[102.0] = 110.0
        tree2[108.0] = 115.0  # This is the maximum
        histories["L1"] = tree2

        assert histories.maxkey() == 108.0

    def test_maxkey_empty_trees(self):
        """Test maxkey with empty trees"""
        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree()

        with pytest.raises(ValueError, match="empty trees"):
            histories.maxkey()

    def test_getdict(self):
        """Test getdict method"""
        histories = HorizonHistories()
        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree

        result = histories.getdict(100.0)
        assert result == {"H1": 120.0}

    def test_randhorizons(self):
        """Test randhorizons generator"""
        histories = HorizonHistories()
        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree

        generator = histories.randhorizons()
        random_horizon = next(generator)
        assert isinstance(random_horizon, dict)
        assert "H1" in random_horizon

    def test_all(self):
        """Test all method"""
        histories = HorizonHistories()
        tree1 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        tree2 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree1
        histories["L1"] = tree2

        result = list(histories.all())
        assert len(result) == 2
        assert isinstance(result[0], dict)

    def test_functional_integral_dict(self):
        """Test functional_integral_dict method"""
        histories = HorizonHistories()
        tree1 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        tree2 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree1
        histories["L1"] = tree2

        result = histories.functional_integral_dict((100.0, 102.0))
        assert result["H1"] > 0
        assert result["L1"] > 0

    def test_functional_integral(self):
        """Test functional_integral method"""
        histories = HorizonHistories()
        tree1 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        tree2 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree1
        histories["L1"] = tree2

        result = histories.functional_integral((100.0, 102.0))
        assert result > 0

    def test_functional_integral_empty_validation(self):
        """Test functional_integral raises ValueError for empty or no trees"""

        # Test lines 526-527: if not self or not all(self.values()): raise
        # ValueError("empty tree or no trees")

        # Test case 1: Empty HorizonHistories (not self)
        empty_histories = HorizonHistories()

        with pytest.raises(ValueError, match="empty tree or no trees"):
            empty_histories.functional_integral((100.0, 200.0))

        # Test case 2: HorizonHistories with empty trees (not all(self.values()))
        histories_with_empty = HorizonHistories()
        histories_with_empty["H1"] = NearestLeafTree()  # Empty tree
        histories_with_empty["L1"] = NearestLeafTree()  # Empty tree

        with pytest.raises(ValueError, match="empty tree or no trees"):
            histories_with_empty.functional_integral((100.0, 200.0))

        # Test case 3: Mix of empty and non-empty trees (not all(self.values()))
        mixed_histories = HorizonHistories()
        mixed_histories["H1"] = NearestLeafTree(
            [(100.0, 120.0), (200.0, 130.0)]
        )  # Non-empty
        mixed_histories["L1"] = NearestLeafTree()  # Empty tree
        mixed_histories["V1"] = NearestLeafTree([(150.0, 110.0)])  # Non-empty

        with pytest.raises(ValueError, match="empty tree or no trees"):
            mixed_histories.functional_integral((100.0, 200.0))

        # Test case 4: All trees are non-empty (should work)
        valid_histories = HorizonHistories()
        valid_histories["H1"] = NearestLeafTree([(100.0, 120.0), (200.0, 130.0)])
        valid_histories["L1"] = NearestLeafTree([(100.0, 110.0), (200.0, 115.0)])

        # This should not raise an error
        result = valid_histories.functional_integral((100.0, 200.0))
        assert result > 0  # Should return a positive value

    def test_functional_integral_bound_handling(self):
        """Test functional_integral bound handling and swapping logic"""

        # Test lines 530-535: elif lo == hi: return NaN if
        # np.isinf(w(self.getdict(lo)))
        #                     else 0.0; else: lo, hi = hi, lo; swapped = True

        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(100.0, 120.0), (200.0, 130.0)])
        histories["L1"] = NearestLeafTree([(100.0, 110.0), (200.0, 115.0)])

        # Test case 1: lo == hi with finite weight function result
        # Lines 530-531: elif lo == hi: return NaN if
        # np.isinf(w(self.getdict(lo))) else 0.0
        result_equal_bounds = histories.functional_integral((150.0, 150.0))
        assert result_equal_bounds == 0.0  # Should return 0.0 for finite w(f)

        # Test case 2: lo == hi with infinite weight function result
        def infinite_weight(f_dict):
            return float("inf")

        result_infinite = histories.functional_integral(
            (150.0, 150.0), w=infinite_weight
        )
        assert np.isnan(result_infinite)  # Should return NaN for infinite w(f)

        # Test case 3: lo > hi (swapped bounds)
        # Lines 532-535: else: lo, hi = hi, lo; swapped = True
        result_normal = histories.functional_integral((100.0, 200.0))
        result_swapped = histories.functional_integral((200.0, 100.0))

        # Swapped bounds should give negative of normal result
        assert result_swapped == pytest.approx(-result_normal)

        # Test with different weight functions
        result_normal_weighted = histories.functional_integral(
            (100.0, 200.0), w=lambda f: sum(f.values())
        )
        result_swapped_weighted = histories.functional_integral(
            (200.0, 100.0), w=lambda f: sum(f.values())
        )

        assert result_swapped_weighted == pytest.approx(-result_normal_weighted)

    def test_functional_integral_equal_bounds_edge_cases(self):
        """Test edge cases for equal bounds in functional_integral"""

        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(100.0, 120.0), (200.0, 130.0)])
        histories["L1"] = NearestLeafTree([(100.0, 110.0), (200.0, 115.0)])

        # Test with different weight functions that return finite values
        def linear_weight(f_dict):
            return sum(f_dict.values())

        result1 = histories.functional_integral((150.0, 150.0), w=linear_weight)
        assert result1 == 0.0

        def quadratic_weight(f_dict):
            return sum(v**2 for v in f_dict.values())

        result2 = histories.functional_integral((150.0, 150.0), w=quadratic_weight)
        assert result2 == 0.0

        # Test with weight function that returns negative infinity
        def neg_infinite_weight(f_dict):
            return float("-inf")

        result3 = histories.functional_integral((150.0, 150.0), w=neg_infinite_weight)
        assert np.isnan(result3)

        # Test at exact key boundaries
        result4 = histories.functional_integral((100.0, 100.0))
        assert result4 == 0.0

        result5 = histories.functional_integral((200.0, 200.0))
        assert result5 == 0.0

    def test_functional_integral_swapped_bounds_comprehensive(self):
        """Test comprehensive scenarios for swapped bounds"""

        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(100.0, 10.0), (150.0, 20.0), (200.0, 30.0)])
        histories["L1"] = NearestLeafTree([(100.0, 5.0), (150.0, 15.0), (200.0, 25.0)])

        # Test various swapped bound scenarios
        test_cases = [
            ((100.0, 200.0), (200.0, 100.0)),
            ((120.0, 180.0), (180.0, 120.0)),
            ((100.0, 150.0), (150.0, 100.0)),
            ((150.0, 200.0), (200.0, 150.0)),
        ]

        for normal_bounds, swapped_bounds in test_cases:
            result_normal = histories.functional_integral(normal_bounds)
            result_swapped = histories.functional_integral(swapped_bounds)

            # Swapped should be negative of normal
            assert result_swapped == pytest.approx(-result_normal)

            # Test with custom weight function
            def max_weight(f_dict):
                return max(f_dict.values()) if f_dict else 0.0

            result_normal_weighted = histories.functional_integral(
                normal_bounds, w=max_weight
            )
            result_swapped_weighted = histories.functional_integral(
                swapped_bounds, w=max_weight
            )

            assert result_swapped_weighted == pytest.approx(-result_normal_weighted)

    def test_functional_integral_weight_function_infinity_cases(self):
        """Test weight function infinity cases with equal bounds"""

        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(100.0, 120.0)])
        histories["L1"] = NearestLeafTree([(100.0, 110.0)])

        # Test various infinity-producing weight functions
        def always_pos_inf(f_dict):
            return float("inf")

        def always_neg_inf(f_dict):
            return float("-inf")

        def conditional_inf(f_dict):
            return float("inf") if sum(f_dict.values()) > 200 else 1.0

        # All should return NaN for equal bounds when weight is infinite
        result1 = histories.functional_integral((100.0, 100.0), w=always_pos_inf)
        assert np.isnan(result1)

        result2 = histories.functional_integral((100.0, 100.0), w=always_neg_inf)
        assert np.isnan(result2)

        result3 = histories.functional_integral((100.0, 100.0), w=conditional_inf)
        assert np.isnan(result3)  # sum(f_dict.values()) = 230 > 200, so returns inf

        # Test with finite weight
        def always_finite(f_dict):
            return 42.0

        result4 = histories.functional_integral((100.0, 100.0), w=always_finite)
        assert result4 == 0.0

    def test_functional_integral_bound_ordering_validation(self):
        """Test that bound handling correctly identifies the ordering relationship"""

        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(100.0, 120.0), (200.0, 130.0)])
        histories["L1"] = NearestLeafTree([(100.0, 110.0), (200.0, 115.0)])

        # Test the three cases: lo < hi, lo == hi, lo > hi

        # Case 1: lo < hi (normal order)
        result_normal = histories.functional_integral((100.0, 200.0))
        assert result_normal > 0  # Should be positive for this data

        # Case 2: lo == hi (equal bounds)
        result_equal = histories.functional_integral((150.0, 150.0))
        assert result_equal == 0.0

        # Case 3: lo > hi (swapped bounds)
        result_swapped = histories.functional_integral((200.0, 100.0))
        assert result_swapped < 0  # Should be negative (opposite of normal)
        assert result_swapped == pytest.approx(-result_normal)

        # Test with floating point precision
        epsilon = 1e-10
        result_nearly_equal = histories.functional_integral((150.0, 150.0 + epsilon))
        assert abs(result_nearly_equal) < 1.0  # Should be very small but not exactly 0

        result_nearly_swapped = histories.functional_integral((150.0 + epsilon, 150.0))
        assert result_nearly_swapped == pytest.approx(-result_nearly_equal)

    def test_functional_integral_empty_samples_edge_cases(self):
        """Test edge cases for empty samples handling"""

        # Test with single data point in each history
        histories = HorizonHistories()
        histories["H1"] = NearestLeafTree([(200.0, 20.0)])
        histories["L1"] = NearestLeafTree([(200.0, 15.0)])

        # Integration range that doesn't include the data point
        # From 100.0 to 150.0 (before the data point at 200.0)
        result = histories.functional_integral((100.0, 150.0))

        # Should use self.getdict(100.0)
        # Both H1 and L1 will return their nearest values (20.0 and 15.0)
        # max(20.0, 15.0) = 20.0
        expected = 20.0 * 50.0  # 20.0 * (150.0 - 100.0)
        assert result == pytest.approx(expected)

        # Test integration range after the data point
        result2 = histories.functional_integral((250.0, 300.0))

        # Should use self.getdict(250.0) which will return the same values
        expected2 = 20.0 * 50.0  # 20.0 * (300.0 - 250.0)
        assert result2 == pytest.approx(expected2)

    def test_weighted_mean_dict(self):
        """Test weighted_mean_dict method"""
        histories = HorizonHistories()
        tree1 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        tree2 = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree1
        histories["L1"] = tree2

        result = histories.weighted_mean_dict((100.0, 102.0))
        assert result["H1"] > 0
        assert result["L1"] > 0

    def test_compress(self):
        """Test compress method"""
        histories = HorizonHistories()
        tree = NearestLeafTree(
            [(100.0, 120.0), (102.0, 110.0), (104.0, 110.0), (107.0, 110.0)]
        )
        histories["H1"] = tree

        histories.compress(threshold=0.05)
        # FIXME : add more complex examples and assertions
        assert len(histories["H1"]) == 3  # Should remove one entry

        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0), (104.0, 110.0)])
        histories["H1"] = tree

        histories.compress(threshold=0.05)
        # FIXME : add more complex examples and assertions
        assert (
            len(histories["H1"]) == 3
        )  # Should not remove any entry when only three entries

        # Test consecutive zero values
        histories = HorizonHistories()
        tree = NearestLeafTree(
            [(100.0, 120.0), (102.0, 0.0), (104.0, 0.0), (107.0, 0.0)]
        )
        histories["H1"] = tree

        histories.compress(threshold=0.05)
        # FIXME : add more complex examples and assertions
        assert len(histories["H1"]) == 3  # Should remove one entry

    def test_compress_remove_deviations(self):
        """Test compress method with remove_deviations functionality"""

        # Test lines 601-608: remove_deviations logic
        histories = HorizonHistories()

        # Create test data with some outlier values
        tree = NearestLeafTree(
            [
                (100.0, 10.0),  # Normal value
                (110.0, 12.0),  # Normal value
                (120.0, 50.0),  # Outlier (much higher than mean)
                (130.0, 11.0),  # Normal value
                (140.0, 13.0),  # Normal value
                (150.0, 0.0),  # Zero value (should be excluded from mean calculation)
                (160.0, 9.0),  # Normal value
                (170.0, 45.0),  # Another outlier
            ]
        )
        histories["H1"] = tree

        # Test line 602: values = numpy.array(items)[:, 1]
        # Test line 603: mean_horizon = values[values != 0].mean()
        # Expected mean of non-zero values: (10 + 12 + 50 + 11 + 13 + 9 + 45) /
        # 7 = 150/7 ≈ 21.43

        # Test lines 604-608: filtering based on deviation_percent
        # With deviation_percent=0.50, threshold = mean * 1.5 = 21.43 * 1.5 ≈ 32.14
        # Values > 32.14 should be removed: 50.0 and 45.0

        original_length = len(histories["H1"])
        histories.compress(remove_deviations=True, deviation_percent=0.50)

        # Should have removed the outliers (50.0 and 45.0)
        assert len(histories["H1"]) < original_length

        # Check that outliers are removed
        remaining_values = [val for _, val in histories["H1"].items()]
        assert 50.0 not in remaining_values
        assert 45.0 not in remaining_values

        # Check that normal values remain
        assert 10.0 in remaining_values
        assert 12.0 in remaining_values
        assert 11.0 in remaining_values
        assert 13.0 in remaining_values
        assert 0.0 in remaining_values  # Zero values should remain
        assert 9.0 in remaining_values

    def test_from_xml(self):
        """Test from_xml class method"""

        # Test lines 643-664: from_xml implementation
        from unittest import mock

        # Mock the LIGO_LW elements
        mock_horizonhistories_elem = mock.Mock()
        mock_horizonhistories_elem.hasAttribute.return_value = True
        mock_horizonhistories_elem.Name = "test_name:horizonhistories"

        # Mock Array elements for instrument histories
        mock_array_h1 = mock.Mock()
        mock_array_h1.hasAttribute.return_value = True
        mock_array_h1.Name = "H1:nearestleaftree"

        mock_array_l1 = mock.Mock()
        mock_array_l1.hasAttribute.return_value = True
        mock_array_l1.Name = "L1:nearestleaftree"

        # Mock the main XML document
        mock_xml = mock.Mock()

        # Configure getElementsByTagName to return appropriate elements
        def mock_get_elements_by_tag_name(tag_name):
            if tag_name == "LIGO_LW":
                return [mock_horizonhistories_elem]
            elif tag_name == "Array":
                return [mock_array_h1, mock_array_l1]
            else:
                return []

        mock_xml.getElementsByTagName.side_effect = mock_get_elements_by_tag_name
        mock_horizonhistories_elem.getElementsByTagName.side_effect = (
            mock_get_elements_by_tag_name
        )

        # Mock NearestLeafTree.from_xml to return test trees
        with mock.patch.object(NearestLeafTree, "from_xml") as mock_from_xml:
            mock_tree_h1 = NearestLeafTree([(100.0, 120.0), (200.0, 130.0)])
            mock_tree_l1 = NearestLeafTree([(100.0, 110.0), (200.0, 115.0)])

            def mock_tree_from_xml(xml_elem, key):
                if key == "H1":
                    return mock_tree_h1
                elif key == "L1":
                    return mock_tree_l1
                else:
                    return NearestLeafTree()

            mock_from_xml.side_effect = mock_tree_from_xml

            # Test the from_xml method
            result = HorizonHistories.from_xml(mock_xml, "test_name")

            # Verify the result
            assert isinstance(result, HorizonHistories)
            assert len(result) == 2
            assert "H1" in result
            assert "L1" in result
            assert result["H1"] == mock_tree_h1
            assert result["L1"] == mock_tree_l1

            # Verify method calls
            mock_xml.getElementsByTagName.assert_called()
            mock_from_xml.assert_any_call(mock_horizonhistories_elem, "H1")
            mock_from_xml.assert_any_call(mock_horizonhistories_elem, "L1")

    def test_from_xml_error_cases(self):
        """Test from_xml error handling"""

        from unittest import mock

        # Test case 1: No HorizonHistories element found
        mock_xml_no_elem = mock.Mock()
        mock_xml_no_elem.getElementsByTagName.return_value = []

        with pytest.raises(
            ValueError,
            match="document must contain exactly 1 HorizonHistories named 'test'",
        ):
            HorizonHistories.from_xml(mock_xml_no_elem, "test")

        # Test case 2: Multiple HorizonHistories elements found
        mock_elem1 = mock.Mock()
        mock_elem1.hasAttribute.return_value = True
        mock_elem1.Name = "test:horizonhistories"

        mock_elem2 = mock.Mock()
        mock_elem2.hasAttribute.return_value = True
        mock_elem2.Name = "test:horizonhistories"

        mock_xml_multi = mock.Mock()
        mock_xml_multi.getElementsByTagName.return_value = [mock_elem1, mock_elem2]

        with pytest.raises(
            ValueError,
            match="document must contain exactly 1 HorizonHistories named 'test'",
        ):
            HorizonHistories.from_xml(mock_xml_multi, "test")

        # Test case 3: Wrong name for HorizonHistories element
        mock_elem_wrong_name = mock.Mock()
        mock_elem_wrong_name.hasAttribute.return_value = True
        mock_elem_wrong_name.Name = "wrong_name:horizonhistories"

        mock_xml_wrong = mock.Mock()
        mock_xml_wrong.getElementsByTagName.return_value = [mock_elem_wrong_name]

        with pytest.raises(
            ValueError,
            match="document must contain exactly 1 HorizonHistories named 'test'",
        ):
            HorizonHistories.from_xml(mock_xml_wrong, "test")

    def test_from_xml_name_filtering(self):
        """Test name filtering logic in from_xml"""

        from unittest import mock

        # Create multiple LIGO_LW elements with different names
        mock_elem_correct = mock.Mock()
        mock_elem_correct.hasAttribute.return_value = True
        mock_elem_correct.Name = "target:horizonhistories"

        mock_elem_wrong1 = mock.Mock()
        mock_elem_wrong1.hasAttribute.return_value = True
        mock_elem_wrong1.Name = "other:horizonhistories"

        mock_elem_wrong2 = mock.Mock()
        mock_elem_wrong2.hasAttribute.return_value = True
        mock_elem_wrong2.Name = "target:something_else"

        mock_elem_no_attr = mock.Mock()
        mock_elem_no_attr.hasAttribute.return_value = False

        # Mock Array elements
        mock_array = mock.Mock()
        mock_array.hasAttribute.return_value = True
        mock_array.Name = "H1:nearestleaftree"

        mock_xml = mock.Mock()

        def mock_get_elements(tag_name):
            if tag_name == "LIGO_LW":
                return [
                    mock_elem_correct,
                    mock_elem_wrong1,
                    mock_elem_wrong2,
                    mock_elem_no_attr,
                ]
            elif tag_name == "Array":
                return [mock_array]
            else:
                return []

        mock_xml.getElementsByTagName.side_effect = mock_get_elements
        mock_elem_correct.getElementsByTagName.side_effect = mock_get_elements

        with mock.patch.object(NearestLeafTree, "from_xml") as mock_from_xml:
            mock_from_xml.return_value = NearestLeafTree([(100.0, 120.0)])

            result = HorizonHistories.from_xml(mock_xml, "target")

            assert isinstance(result, HorizonHistories)
            assert len(result) == 1
            assert "H1" in result

    def test_from_xml_array_name_parsing(self):
        """Test Array element name parsing in from_xml"""

        from unittest import mock

        # Mock HorizonHistories element
        mock_horizonhistories = mock.Mock()
        mock_horizonhistories.hasAttribute.return_value = True
        mock_horizonhistories.Name = "test:horizonhistories"

        # Mock Array elements with various names
        mock_array_h1 = mock.Mock()
        mock_array_h1.hasAttribute.return_value = True
        mock_array_h1.Name = "H1:nearestleaftree"

        mock_array_l1 = mock.Mock()
        mock_array_l1.hasAttribute.return_value = True
        mock_array_l1.Name = "L1:nearestleaftree"

        mock_array_v1 = mock.Mock()
        mock_array_v1.hasAttribute.return_value = True
        mock_array_v1.Name = "V1:nearestleaftree"

        # Array with wrong suffix (should be ignored)
        mock_array_wrong = mock.Mock()
        mock_array_wrong.hasAttribute.return_value = True
        mock_array_wrong.Name = "H1:wrongtype"

        # Array without Name attribute (should be ignored)
        mock_array_no_attr = mock.Mock()
        mock_array_no_attr.hasAttribute.return_value = False

        mock_xml = mock.Mock()

        def mock_get_elements(tag_name):
            if tag_name == "LIGO_LW":
                return [mock_horizonhistories]
            elif tag_name == "Array":
                return [
                    mock_array_h1,
                    mock_array_l1,
                    mock_array_v1,
                    mock_array_wrong,
                    mock_array_no_attr,
                ]
            else:
                return []

        mock_xml.getElementsByTagName.side_effect = mock_get_elements
        mock_horizonhistories.getElementsByTagName.side_effect = mock_get_elements

        with mock.patch.object(NearestLeafTree, "from_xml") as mock_from_xml:
            mock_from_xml.return_value = NearestLeafTree([(100.0, 120.0)])

            result = HorizonHistories.from_xml(mock_xml, "test")

            # Should have created trees for H1, L1, V1 but not the wrong/missing ones
            assert len(result) == 3
            assert "H1" in result
            assert "L1" in result
            assert "V1" in result

            # Verify correct calls to NearestLeafTree.from_xml
            mock_from_xml.assert_any_call(mock_horizonhistories, "H1")
            mock_from_xml.assert_any_call(mock_horizonhistories, "L1")
            mock_from_xml.assert_any_call(mock_horizonhistories, "V1")
            assert mock_from_xml.call_count == 3

    def test_from_xml_empty_arrays(self):
        """Test from_xml with no Array elements"""

        from unittest import mock

        mock_horizonhistories = mock.Mock()
        mock_horizonhistories.hasAttribute.return_value = True
        mock_horizonhistories.Name = "test:horizonhistories"

        mock_xml = mock.Mock()

        def mock_get_elements(tag_name):
            if tag_name == "LIGO_LW":
                return [mock_horizonhistories]
            elif tag_name == "Array":
                return []  # No Array elements
            else:
                return []

        mock_xml.getElementsByTagName.side_effect = mock_get_elements
        mock_horizonhistories.getElementsByTagName.side_effect = mock_get_elements

        result = HorizonHistories.from_xml(mock_xml, "test")

        # Should return empty HorizonHistories
        assert isinstance(result, HorizonHistories)
        assert len(result) == 0

    def test_from_xml_complex_instrument_names(self):
        """Test from_xml with complex instrument names"""

        from unittest import mock

        mock_horizonhistories = mock.Mock()
        mock_horizonhistories.hasAttribute.return_value = True
        mock_horizonhistories.Name = "test:horizonhistories"

        # Array with complex instrument name containing colons
        mock_array_complex = mock.Mock()
        mock_array_complex.hasAttribute.return_value = True
        mock_array_complex.Name = "H1:subsystem:nearestleaftree"

        mock_xml = mock.Mock()

        def mock_get_elements(tag_name):
            if tag_name == "LIGO_LW":
                return [mock_horizonhistories]
            elif tag_name == "Array":
                return [mock_array_complex]
            else:
                return []

        mock_xml.getElementsByTagName.side_effect = mock_get_elements
        mock_horizonhistories.getElementsByTagName.side_effect = mock_get_elements

        with mock.patch.object(NearestLeafTree, "from_xml") as mock_from_xml:
            mock_from_xml.return_value = NearestLeafTree([(100.0, 120.0)])

            result = HorizonHistories.from_xml(mock_xml, "test")

            # Should correctly parse "H1:subsystem" as the key
            assert len(result) == 1
            assert "H1:subsystem" in result

            # Verify NearestLeafTree.from_xml was called with correct key
            mock_from_xml.assert_called_once_with(mock_horizonhistories, "H1:subsystem")

    # FIXME
    # @mock.patch("strike.stats.horizonhistory.ligolw_array.Array.get_array")
    # def test_from_xml(self, mock_get_array):
    #     """Test from_xml method"""
    #     mock_tree = mock.Mock()
    #     mock_tree.array = np.array([[100.0, 120.0], [102.0, 110.0]])
    #     mock_get_array.return_value = mock_tree

    #     # Mock the HorizonHistories element with the correct Name attribute
    #     mock_horizon_histories_elem = mock.Mock()
    #     mock_horizon_histories_elem.getAttribute.side_effect = (
    #         lambda name: "horizon_history:horizonhistories" if name == "Name" else ""
    #     )

    #     # Mock the XML document to return exactly one HorizonHistories element
    #     mock_xml = mock.Mock()
    #     mock_xml.getElementsByTagName.return_value = [mock_horizon_histories_elem]

    #     histories = HorizonHistories.from_xml(mock_xml, "horizon_history")
    #     assert isinstance(histories, HorizonHistories)
    #     mock_get_array.assert_called_once_with(
    #         mock_xml, "horizon_history:horizonhistories"
    #     )

    def test_to_xml(self):
        """Test to_xml method"""
        histories = HorizonHistories()
        tree = NearestLeafTree([(100.0, 120.0), (102.0, 110.0)])
        histories["H1"] = tree

        xml_element = histories.to_xml("horizon_history")
        assert xml_element.tagName == "LIGO_LW"
        assert xml_element.getAttribute("Name") == "horizon_history:horizonhistories"

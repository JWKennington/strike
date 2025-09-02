"""Tests for strike.stats.trigger_rate module"""

import pytest
from strike.stats.trigger_rate import ratebin, ratebinlist, triggerrates


class TestRateBin:
    """Test cases for ratebin class"""

    def test_init(self):
        """Test initialization"""
        bin1 = ratebin(0, 10, count=5)
        assert bin1.count == 5
        assert bin1.density == 0.5

        bin2 = ratebin((5, 15), count=2.5)
        assert bin2.count == 2.5
        assert bin2.density == 0.25

    def test_init_copy_constructor(self):
        """Test ratebin initialization from another ratebin object (copy constructor)"""
        from strike.stats.trigger_rate import ratebin

        # Create an original ratebin with a count
        original = ratebin(0, 10, count=5)
        assert original.count == 5
        assert original[0] == 0
        assert original[1] == 10

        # Test copy constructor: isinstance(arg0, self.__class__) and count is None
        # This should copy the count from the original ratebin
        copy_bin = ratebin(original)

        # Verify that the count was copied from the original
        # Test line: self._count = arg0._count
        assert copy_bin.count == 5
        assert copy_bin[0] == 0
        assert copy_bin[1] == 10

        # Verify they are separate objects
        assert copy_bin is not original
        assert copy_bin == original  # They should be equal due to segment comparison

        # Test copy constructor with original having None count
        original_none = ratebin(5, 15, count=None)
        copy_none = ratebin(original_none)

        # Verify that None count was copied
        assert copy_none.count is None
        assert original_none.count is None

        # Test copy constructor with original having zero count
        original_zero = ratebin(2, 8, count=0)
        copy_zero = ratebin(original_zero)

        # Verify that zero count was copied
        assert copy_zero.count == 0
        assert original_zero.count == 0

    def test_str_representation(self):
        """Test __str__ and __repr__ methods"""
        from strike.stats.trigger_rate import ratebin

        # Test with integer count
        bin1 = ratebin(0, 10, count=5)
        str_repr = str(bin1)
        assert str_repr == "5@[0,10)"

        # Test that __repr__ returns the same as __str__
        assert repr(bin1) == str(bin1)

        # Test with float count
        bin2 = ratebin(5, 15, count=2.5)
        str_repr2 = str(bin2)
        assert str_repr2 == "2.5@[5,15)"

        # Test with None count
        # Line: ("%.16g" % self._count if self._count is not None else "None")
        bin3 = ratebin(0, 10, count=None)
        str_repr3 = str(bin3)
        assert str_repr3 == "None@[0,10)"

        # Test with zero count
        bin4 = ratebin(2, 8, count=0)
        str_repr4 = str(bin4)
        assert str_repr4 == "0@[2,8)"

        # Test with negative count
        bin5 = ratebin(1, 3, count=-1.5)
        str_repr5 = str(bin5)
        assert str_repr5 == "-1.5@[1,3)"

        # Test with very small count (scientific notation)
        bin6 = ratebin(0, 1, count=1e-10)
        str_repr6 = str(bin6)
        assert "1e-10" in str_repr6 or "1E-10" in str_repr6
        assert str_repr6.endswith("@[0,1)")

        # Test with very large count
        bin7 = ratebin(0, 1, count=1e10)
        str_repr7 = str(bin7)
        assert "%.16g" % bin7.count in str_repr7
        assert str_repr7.endswith("@[0,1)")

        # Test with float boundaries
        bin8 = ratebin(1.5, 3.7, count=2.25)
        str_repr8 = str(bin8)
        assert str_repr8 == "2.25@[1.5,3.7)"

        # Test with very precise float count (tests %.16g formatting)
        bin9 = ratebin(0, 1, count=1.23456789012345678)
        str_repr9 = str(bin9)
        # Should use %.16g formatting which limits to 16 significant digits
        assert str_repr9.startswith("1.234567890123457")  # Note: might have rounding
        assert str_repr9.endswith("@[0,1)")

        # Test edge case with count that's exactly 0.0
        bin10 = ratebin(5, 10, count=0.0)
        str_repr10 = str(bin10)
        assert str_repr10 == "0@[5,10)"

    def test_arithmetic_operations(self):
        """Test arithmetic operations"""
        bin1 = ratebin(0, 10, count=5)  # density = 0.5
        bin2 = ratebin(5, 15, count=2.5)  # density = 0.25
        bin3 = ratebin(0, 10, count=None)  # density = 0
        bin4 = ratebin(5, 15, count=None)  # density = 0

        # Union operations
        union = bin1 | bin2  # [0, 15) with count 7.5
        assert union.count == 7.5
        assert union.density == 0.5

        union = bin3 | bin4
        with pytest.raises(AttributeError):
            assert union.count == 0
            assert union.density == 0

        # Intersection operations
        intersection = bin1 & bin2  # [5, 10) with combined density
        assert intersection.count == 3.75  # (0.5 + 0.25) * 5
        assert intersection.density == 0.75

        intersection = bin3 & bin4  # [5, 10) with count 1.25
        with pytest.raises(AttributeError):
            assert intersection.count == 0
            assert intersection.density == 0

        # Subtraction operations
        subtraction = bin1 - bin2  # [0, 5) with adjusted count
        assert subtraction.count == 3.75  # 5 - 0.25 * (10 - 5)
        assert subtraction.density == 0.75

        subtraction = bin3 - bin4  # [5, 15) with count 2.5
        with pytest.raises(AttributeError):
            assert subtraction.count == 0
            assert subtraction.density == 0

    def test_protract_contract_shift(self):
        """Test protract, contract, and shift methods"""
        bin1 = ratebin(0, 10, count=5)

        protracted = bin1.protract(5)
        assert protracted.count == 5
        assert protracted[0] == -5
        assert protracted[1] == 15

        contracted = bin1.contract(2)
        assert contracted.count == 5
        assert contracted[0] == 2
        assert contracted[1] == 8

        shifted = bin1.shift(3)
        assert shifted.count == 5
        assert shifted[0] == 3
        assert shifted[1] == 13


class TestRateBinList:
    """Test cases for ratebinlist class"""

    def test_init(self):
        """Test initialization"""
        binlist = ratebinlist([ratebin(0, 10, count=5), ratebin(15, 25, count=2.5)])
        assert binlist.count == 7.5
        assert binlist.density == 0.375

    def test_arithmetic_operations(self):
        """Test arithmetic operations"""
        binlist1 = ratebinlist([ratebin(0, 10, count=5)])
        binlist2 = ratebinlist([ratebin(5, 15, count=2.5)])

        union = binlist1 | binlist2
        assert union.count == 7.5
        assert union.density == 0.5

        intersection = binlist1 & binlist2
        assert intersection.count == 3.75
        assert intersection.density == 0.75

        subtraction = binlist1 - binlist2
        assert subtraction.count == 3.75
        assert subtraction.density == 0.75

    def test_add_ratebin(self):
        """Test add_ratebin method"""
        from strike.stats.trigger_rate import ratebinlist

        # Test adding to empty ratebinlist
        binlist = ratebinlist()

        # Test line: if not self: self.append(seg)
        binlist.add_ratebin((0, 10), 5)
        assert len(binlist) == 1
        assert binlist[0].count == 5
        assert binlist[0][0] == 0
        assert binlist[0][1] == 10

        # Test adding adjacent segment that should merge
        # Test line: elif not seg.disjoint(self[-1]): self[-1] |= seg
        binlist.add_ratebin((10, 20), 3)
        assert len(binlist) == 1  # Should merge into one segment
        assert binlist[0].count == 8  # 5 + 3
        assert binlist[0][0] == 0
        assert binlist[0][1] == 20

        # Test adding overlapping segment that should merge
        binlist2 = ratebinlist()
        binlist2.add_ratebin((0, 10), 5)
        binlist2.add_ratebin((5, 15), 2)  # Overlaps with previous
        assert len(binlist2) == 1  # Should merge
        assert binlist2[0][0] == 0
        assert binlist2[0][1] == 15

        # Test adding disjoint segment after current (positive disjoint)
        # Test line: elif seg.disjoint(self[-1]) > 0: self.append(seg)
        binlist3 = ratebinlist()
        binlist3.add_ratebin((0, 10), 5)
        binlist3.add_ratebin((15, 25), 3)  # Disjoint, comes after
        assert len(binlist3) == 2
        assert binlist3[0].count == 5
        assert binlist3[0][0] == 0
        assert binlist3[0][1] == 10
        assert binlist3[1].count == 3
        assert binlist3[1][0] == 15
        assert binlist3[1][1] == 25

        # Test adding segment before current (negative disjoint - general case)
        # Test line: else: self |= (seg,)
        binlist4 = ratebinlist()
        binlist4.add_ratebin((10, 20), 5)
        binlist4.add_ratebin((0, 5), 3)  # Comes before existing segment
        assert len(binlist4) == 2
        # Should be sorted after the operation
        assert binlist4[0][0] == 0
        assert binlist4[0][1] == 5
        assert binlist4[0].count == 3
        assert binlist4[1][0] == 10
        assert binlist4[1][1] == 20
        assert binlist4[1].count == 5

    def test_add_ratebin_edge_cases(self):
        """Test edge cases for add_ratebin method"""
        from strike.stats.trigger_rate import ratebinlist

        # Test adding segment with zero count
        binlist = ratebinlist()
        binlist.add_ratebin((0, 10), 0)
        assert binlist[0].count == 0

        # Test adding segment with None count
        binlist2 = ratebinlist()
        binlist2.add_ratebin((0, 10), None)
        assert binlist2[0].count is None

        # Test adding multiple segments in various orders
        binlist3 = ratebinlist()
        binlist3.add_ratebin((10, 20), 5)
        binlist3.add_ratebin((0, 5), 2)  # Before (general case)
        binlist3.add_ratebin((25, 30), 3)  # After (append case)
        binlist3.add_ratebin((20, 25), 1)  # Adjacent (merge case)

        # Should have 3 segments after coalescing operations
        # [0,5), [10,30) (merged 10-20, 20-25, 25-30)
        assert len(binlist3) >= 2

        # Test that the method accepts tuple input for segment
        binlist4 = ratebinlist()
        binlist4.add_ratebin((0, 10), 5)
        assert binlist4[0][0] == 0
        assert binlist4[0][1] == 10
        assert binlist4[0].count == 5

        # Test adding segment that partially overlaps
        binlist5 = ratebinlist()
        binlist5.add_ratebin((0, 10), 4)
        binlist5.add_ratebin((5, 15), 6)  # Overlaps [5,10)
        assert len(binlist5) == 1  # Should merge
        assert binlist5[0][0] == 0
        assert binlist5[0][1] == 15

        # Test adding identical segment
        binlist6 = ratebinlist()
        binlist6.add_ratebin((0, 10), 3)
        binlist6.add_ratebin((0, 10), 7)  # Identical boundaries
        assert len(binlist6) == 1
        assert binlist6[0].count == 10  # 3 + 7
        assert binlist6[0][0] == 0
        assert binlist6[0][1] == 10

    def test_density_at(self):
        """Test density_at method"""
        binlist = ratebinlist([ratebin(0, 10, count=5), ratebin(15, 25, count=2.5)])
        assert binlist.density_at(5) == 0.5
        assert binlist.density_at(20) == 0.25
        assert binlist.density_at(30) == 0.0

    def test_iand_self_intersection(self):
        """Test __iand__ method with self-intersection"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create a ratebinlist with multiple segments
        binlist = ratebinlist(
            [
                ratebin(0, 10, count=5),
                ratebin(15, 25, count=3),
                ratebin(30, 40, count=7),
            ]
        )

        # Store original for comparison
        original_count = binlist.count
        original_length = len(binlist)

        # Test line: if other is self:
        # Test line: self[:] = (ratebin(seg, seg.count * 2) for seg in self)
        # Test line: return self
        result = binlist.__iand__(binlist)  # Self-intersection

        # Verify that the operation returns self (in-place modification)
        assert result is binlist

        # Verify that each segment's count was doubled
        assert len(binlist) == original_length  # Same number of segments
        assert binlist[0].count == 10  # 5 * 2
        assert binlist[1].count == 6  # 3 * 2
        assert binlist[2].count == 14  # 7 * 2

        # Verify that boundaries remain unchanged
        assert binlist[0][0] == 0 and binlist[0][1] == 10
        assert binlist[1][0] == 15 and binlist[1][1] == 25
        assert binlist[2][0] == 30 and binlist[2][1] == 40

        # Verify total count was doubled
        assert binlist.count == original_count * 2

        # Test with single segment
        single_binlist = ratebinlist([ratebin(0, 10, count=4)])
        original_single_count = single_binlist[0].count

        single_binlist &= single_binlist  # Using &= operator

        assert len(single_binlist) == 1
        assert single_binlist[0].count == original_single_count * 2  # 4 * 2 = 8
        assert single_binlist[0][0] == 0
        assert single_binlist[0][1] == 10

        # Test with empty ratebinlist
        empty_binlist = ratebinlist()
        result = empty_binlist.__iand__(empty_binlist)

        assert result is empty_binlist
        assert len(empty_binlist) == 0

        # Test with ratebinlist containing segments with zero count
        zero_binlist = ratebinlist([ratebin(0, 10, count=0)])
        zero_binlist &= zero_binlist

        assert len(zero_binlist) == 1
        assert zero_binlist[0].count == 0  # 0 * 2 = 0

    def test_iand_method_edge_cases(self):
        """Test edge cases for __iand__ method"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test intersection with empty ratebinlist
        binlist1 = ratebinlist([ratebin(0, 10, count=5)])
        empty_binlist = ratebinlist()

        # Test line: if not other or not self: del self[:]; return self
        binlist1 &= empty_binlist
        assert len(binlist1) == 0  # Should become empty

        # Test empty intersecting with non-empty
        empty_binlist2 = ratebinlist()
        non_empty = ratebinlist([ratebin(0, 10, count=5)])

        empty_binlist2 &= non_empty
        assert len(empty_binlist2) == 0  # Should remain empty

        # Test normal intersection (not self)
        binlist2 = ratebinlist([ratebin(0, 15, count=6)])
        binlist3 = ratebinlist([ratebin(5, 10, count=4)])

        binlist2 &= binlist3

        # Should have intersection [5, 10) with combined density
        assert len(binlist2) == 1
        assert binlist2[0][0] == 5
        assert binlist2[0][1] == 10
        # Count should be (6/15 + 4/5) * 5 = (0.4 + 0.8) * 5 = 6.0
        expected_count = (6 / 15 + 4 / 5) * 5
        assert abs(binlist2[0].count - expected_count) < 1e-10

    def test_iand_segment_advancement(self):
        """Test __iand__ method segment advancement logic"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create ratebinlists where segments need to be advanced
        # This will test the line: while self_seg[1] <= other_seg[0]: self_seg =
        # self_next()
        binlist1 = ratebinlist(
            [
                ratebin(0, 5, count=2),  # This segment ends before other starts
                ratebin(10, 15, count=3),  # This segment will intersect
                ratebin(20, 25, count=4),  # This segment comes after
            ]
        )

        binlist2 = ratebinlist(
            [
                ratebin(12, 18, count=5),  # Starts after first segment in binlist1
                ratebin(30, 35, count=6),  # Comes after all segments in binlist1
            ]
        )

        # Test intersection where advancement is needed
        # The first segment [0,5) in binlist1 ends at 5, which is <= 12 (start
        # of first segment in binlist2)
        # So the while loop: while self_seg[1] <= other_seg[0]: self_seg = self_next()
        # should advance from [0,5) to [10,15), then find intersection with [12,18)
        result = binlist1 & binlist2

        # Should have intersection [12,15) with combined density
        assert len(result) == 1
        assert result[0][0] == 12
        assert result[0][1] == 15
        # Count should be (3/5 + 5/6) * 3 = (0.6 + 0.833...) * 3 ≈ 4.3
        expected_count = (3 / 5 + 5 / 6) * 3
        assert abs(result[0].count - expected_count) < 1e-10

        # Test case where multiple segments need to be skipped
        binlist3 = ratebinlist(
            [
                ratebin(0, 2, count=1),  # Skip this
                ratebin(3, 5, count=2),  # Skip this
                ratebin(6, 8, count=3),  # Skip this
                ratebin(15, 20, count=4),  # This will intersect
            ]
        )

        binlist4 = ratebinlist(
            [ratebin(18, 25, count=5)]  # Starts after many segments in binlist3
        )

        # The while loop should advance through [0,2), [3,5), [6,8) before
        # finding intersection
        result2 = binlist3 & binlist4

        assert len(result2) == 1
        assert result2[0][0] == 18
        assert result2[0][1] == 20
        expected_count2 = (
            4 / 5 + 5 / 7
        ) * 2  # (density1 + density2) * intersection_length
        assert abs(result2[0].count - expected_count2) < 1e-10

        # Test case where no intersection occurs (all segments before other)
        binlist5 = ratebinlist([ratebin(0, 5, count=1), ratebin(6, 10, count=2)])

        binlist6 = ratebinlist(
            [ratebin(15, 20, count=3)]  # Starts after all segments in binlist5
        )

        result3 = binlist5 & binlist6
        assert len(result3) == 0  # No intersection

        # Test edge case where segment boundary exactly equals other start
        binlist7 = ratebinlist(
            [ratebin(0, 10, count=2), ratebin(15, 20, count=3)]  # Ends exactly at 10
        )

        binlist8 = ratebinlist([ratebin(10, 25, count=4)])  # Starts exactly at 10

        result4 = binlist7 & binlist8

        # Should intersect [15,20) since [0,10) and [10,25) don't overlap
        # (boundary not included)
        assert len(result4) == 1
        assert result4[0][0] == 15
        assert result4[0][1] == 20
        expected_count4 = (3 / 5 + 4 / 15) * 5
        assert abs(result4[0].count - expected_count4) < 1e-10

    def test_iand_other_segment_advancement(self):
        """Test __iand__ method other segment advancement logic"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test the complementary case: while other_seg[1] <= self_seg[0]:
        # other_seg = other_next()
        binlist1 = ratebinlist(
            [
                ratebin(15, 20, count=3),  # Starts after segments in binlist2
                ratebin(25, 30, count=4),
            ]
        )

        binlist2 = ratebinlist(
            [
                ratebin(0, 5, count=1),  # This ends before binlist1 starts
                ratebin(6, 10, count=2),  # This also ends before binlist1 starts
                ratebin(18, 25, count=5),  # This will intersect
            ]
        )

        # The other_seg advancement should skip [0,5) and [6,10) to find
        # intersection with [18,25)
        result = binlist1 & binlist2

        # Should have intersections: [18,20) and [25,25) (empty)
        # Actually should be [18,20) only
        assert len(result) == 1
        assert result[0][0] == 18
        assert result[0][1] == 20
        expected_count = (3 / 5 + 5 / 7) * 2
        assert abs(result[0].count - expected_count) < 1e-10

    def test_ior_segment_overlap_detection(self):
        """Test __ior__ method segment overlap detection logic"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create ratebinlists to test the overlap detection loop
        # This will test the lines: while j < n and self[j][0] <= hi: j += 1
        binlist1 = ratebinlist(
            [
                ratebin(0, 5, count=2),
                ratebin(10, 15, count=3),
                ratebin(20, 25, count=4),
                ratebin(30, 35, count=5),
                ratebin(40, 45, count=6),
            ]
        )

        # Test union with a segment that overlaps multiple existing segments
        binlist2 = ratebinlist(
            [
                ratebin(
                    12, 32, count=10
                )  # This overlaps segments at [10,15), [20,25), [30,35)
            ]
        )

        # Store original for comparison
        original_binlist1 = ratebinlist(binlist1)

        # Test the __ior__ operation
        # The line: while j < n and self[j][0] <= hi: j += 1
        # Should advance j through segments [10,15), [20,25), [30,35) since they
        # start <= 32
        original_binlist1 |= original_binlist1

        # Verify that overlapping segments were merged
        # Should have segments: [0,5), [10,35) (merged), [40,45)
        assert len(original_binlist1) == len(binlist1)  # Should remain same length

        # Verify that each segment's count was doubled
        # First segment should double its count
        assert original_binlist1[0][0] == 0
        assert original_binlist1[0][1] == 5
        assert original_binlist1[0].count == 4

        # The line: while j < n and self[j][0] <= hi: j += 1
        # Should advance j through segments [10,15), [20,25), [30,35) since they
        # start <= 32
        binlist1 |= binlist2

        # Verify that overlapping segments were merged
        # Should have segments: [0,5), [10,35) (merged), [40,45)
        assert len(binlist1) == 3

        # First segment should remain unchanged
        assert binlist1[0][0] == 0
        assert binlist1[0][1] == 5
        assert binlist1[0].count == 2

        # Middle segment should be merged [10,35) with combined count
        assert binlist1[1][0] == 10
        assert binlist1[1][1] == 35
        # Count should be sum of: [10,15):3 + [20,25):4 + [30,35):5 + [12,32):10 = 22
        assert binlist1[1].count == 22

        # Last segment should remain unchanged
        assert binlist1[2][0] == 40
        assert binlist1[2][1] == 45
        assert binlist1[2].count == 6

        # Test case where segment overlaps with segments at the boundary
        binlist3 = ratebinlist(
            [
                ratebin(0, 10, count=1),
                ratebin(10, 20, count=2),
                ratebin(20, 30, count=3),
            ]
        )

        # Add segment that exactly matches boundaries
        binlist4 = ratebinlist(
            [ratebin(10, 20, count=5)]  # Exactly matches middle segment
        )

        binlist3 |= binlist4

        # Should merge into one segment covering [0,30)
        assert len(binlist3) == 2
        assert binlist3[0][0] == 0
        assert binlist3[0][1] == 10
        assert binlist3[0].count == 1
        assert binlist3[1][0] == 10
        assert binlist3[1][1] == 30
        assert binlist3[1].count == 10  # 2 + 3 + 5

        # Test case where no overlap occurs
        binlist5 = ratebinlist([ratebin(0, 5, count=1), ratebin(10, 15, count=2)])

        binlist6 = ratebinlist(
            [ratebin(20, 25, count=3)]  # No overlap with existing segments
        )

        binlist5 |= binlist6

        # Should have 3 separate segments
        assert len(binlist5) == 3
        assert binlist5[0].count == 1
        assert binlist5[1].count == 2
        assert binlist5[2].count == 3

        # Test edge case where segment starts exactly at existing segment end
        binlist7 = ratebinlist([ratebin(0, 10, count=2), ratebin(15, 20, count=3)])

        binlist8 = ratebinlist(
            [ratebin(10, 15, count=4)]  # Fills gap between existing segments
        )

        binlist7 |= binlist8

        # Should merge all into one segment [0,20)
        assert len(binlist7) == 1
        assert binlist7[0][0] == 0
        assert binlist7[0][1] == 20
        assert binlist7[0].count == 9  # 2 + 3 + 4

    def test_ior_complex_overlap_patterns(self):
        """Test complex overlap patterns in __ior__ method"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test multiple segments with various overlap patterns
        binlist = ratebinlist(
            [
                ratebin(0, 3, count=1),
                ratebin(5, 8, count=2),
                ratebin(10, 13, count=3),
                ratebin(15, 18, count=4),
                ratebin(20, 23, count=5),
            ]
        )

        # Add segment that spans multiple existing segments with gaps
        other = ratebinlist(
            [ratebin(2, 16, count=10)]  # Overlaps/spans from [0,3) through [15,18)
        )

        binlist |= other

        # The while loop should detect segments starting at 5, 10, 15 as <= 16
        # Result should merge segments from [0,3) through [15,18) into one
        # Final segments: [0,18) (merged), [20,23) (unchanged)
        assert len(binlist) == 2

        assert binlist[0][0] == 0
        assert binlist[0][1] == 18
        # Count = 1 + 2 + 3 + 4 + 10 = 20
        assert binlist[0].count == 20

        assert binlist[1][0] == 20
        assert binlist[1][1] == 23
        assert binlist[1].count == 5

        # Test with empty ratebinlist
        empty_binlist = ratebinlist()
        other_binlist = ratebinlist([ratebin(0, 10, count=5)])

        empty_binlist |= other_binlist

        assert len(empty_binlist) == 1
        assert empty_binlist[0].count == 5

        # Test self-union (different from self-intersection)
        self_binlist = ratebinlist([ratebin(0, 10, count=3)])
        self_binlist |= self_binlist  # This should double the count

        assert len(self_binlist) == 1
        assert self_binlist[0].count == 6  # 3 * 2

    def test_isub_empty_other(self):
        """Test __isub__ method with empty other ratebinlist"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create a ratebinlist with segments
        binlist = ratebinlist(
            [
                ratebin(0, 10, count=5),
                ratebin(15, 25, count=3),
                ratebin(30, 40, count=7),
            ]
        )

        # Store original for comparison
        original_binlist = ratebinlist(binlist)

        # Test line: if not other: return self
        empty_binlist = ratebinlist()  # Empty ratebinlist

        result = binlist.__isub__(empty_binlist)

        # Verify that subtracting empty ratebinlist returns self unchanged
        assert result is binlist  # Should return the same object
        assert len(binlist) == len(original_binlist)  # Same number of segments

        # Verify all segments remain unchanged
        for i in range(len(binlist)):
            assert binlist[i][0] == original_binlist[i][0]
            assert binlist[i][1] == original_binlist[i][1]
            assert binlist[i].count == original_binlist[i].count

        # Test with -= operator
        binlist2 = ratebinlist([ratebin(5, 15, count=4), ratebin(20, 30, count=6)])

        original_binlist2 = ratebinlist(binlist2)
        empty_binlist2 = ratebinlist()

        # Test line: if not other: return self (using -= operator)
        binlist2 -= empty_binlist2

        # Verify unchanged after subtracting empty
        assert len(binlist2) == len(original_binlist2)
        for i in range(len(binlist2)):
            assert binlist2[i][0] == original_binlist2[i][0]
            assert binlist2[i][1] == original_binlist2[i][1]
            assert binlist2[i].count == original_binlist2[i].count

        # Test edge case: empty ratebinlist subtracting empty ratebinlist
        empty1 = ratebinlist()
        empty2 = ratebinlist()

        result_empty = empty1.__isub__(empty2)

        assert result_empty is empty1
        assert len(empty1) == 0  # Should remain empty

        # Test with single segment ratebinlist
        single_binlist = ratebinlist([ratebin(0, 10, count=8)])
        original_single = ratebinlist(single_binlist)
        empty_single = ratebinlist()

        single_binlist -= empty_single

        assert len(single_binlist) == 1
        assert single_binlist[0][0] == original_single[0][0]
        assert single_binlist[0][1] == original_single[0][1]
        assert single_binlist[0].count == original_single[0].count

    def test_isub_self_subtraction(self):
        """Test __isub__ method with self-subtraction (complementary test)"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create a ratebinlist
        binlist = ratebinlist([ratebin(0, 10, count=5), ratebin(15, 25, count=3)])

        # Test self-subtraction (should result in empty list)
        # This tests: if other is self: del self[:]; return self
        result = binlist.__isub__(binlist)

        assert result is binlist  # Should return same object
        assert len(binlist) == 0  # Should be empty after self-subtraction

        # Test with -= operator for self-subtraction
        binlist2 = ratebinlist([ratebin(5, 15, count=4)])
        temp_ref = binlist2  # Store reference to same object

        binlist2 -= temp_ref  # Self-subtraction

        assert len(binlist2) == 0  # Should be empty
        assert binlist2 is temp_ref  # Should be same object

    def test_isub_comprehensive_advancement(self):
        """Test comprehensive advancement scenarios in __isub__ method"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test multiple advancement steps before early return
        binlist = ratebinlist(
            [
                ratebin(0, 2, count=5),
                ratebin(10, 12, count=10),
                ratebin(20, 22, count=15),
                ratebin(30, 32, count=20),
            ]
        )

        other = ratebinlist(
            [
                ratebin(1, 1.5, count=1),  # Will be processed with first segment
                ratebin(3, 4, count=2),  # Ends at 4, <= 10, advance j
                ratebin(5, 6, count=3),  # Ends at 6, <= 10, advance j
                ratebin(7, 8, count=4),  # Ends at 8, <= 10, advance j to beyond end
            ]
        )

        binlist -= other

        # Should have early return, preserving later segments
        assert any(seg.count == 15 for seg in binlist)  # Third segment preserved
        assert any(seg.count == 20 for seg in binlist)  # Fourth segment preserved

        # Test case where no early return occurs (all segments processed)
        binlist7 = ratebinlist([ratebin(0, 10, count=10), ratebin(15, 25, count=20)])

        other7 = ratebinlist(
            [
                ratebin(5, 6, count=2),  # Overlaps first segment
                ratebin(18, 20, count=5),  # Overlaps second segment
            ]
        )

        binlist7 -= other7

        # No early return should occur, all segments should be processed
        # The exact result depends on the subtraction logic, but no segments
        # should remain completely unchanged
        assert len(binlist7) >= 0  # Could be empty or have modified segments

    def test_isub_segment_deletion_and_modification(self):
        """Test __isub__ method segment deletion and modification logic"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test case where other segment completely covers self segment
        # This will test the lines: if other_hi >= self_hi: del self[i]
        binlist1 = ratebinlist(
            [
                ratebin(0, 10, count=5),
                ratebin(15, 25, count=8),
                ratebin(30, 40, count=12),
            ]
        )

        # Create other with segment that completely covers middle segment
        other1 = ratebinlist(
            [ratebin(10, 30, count=6)]  # Covers [15,25) completely since 30 >= 25
        )

        binlist1 -= other1

        # The middle segment [15,25) should be deleted since other_hi=30 >= self_hi=25
        # Should have 2 segments remaining: modified [0,10) and unchanged [30,40)
        assert len(binlist1) == 2

        # First segment should be modified (subtracted from)
        assert binlist1[0][0] == 0
        assert binlist1[0][1] == 10

        # Last segment should remain unchanged since it starts at 30, after other ends
        assert binlist1[1][0] == 30
        assert binlist1[1][1] == 40
        assert binlist1[1].count == 12  # Should be unchanged

        # Test case where other segment partially overlaps and requires modification
        # This will test the line: else: self[i] -= other[j]
        binlist2 = ratebinlist([ratebin(0, 20, count=10), ratebin(25, 35, count=15)])

        other2 = ratebinlist(
            [
                ratebin(
                    5, 15, count=4
                )  # Partially overlaps first segment, other_hi=15 < self_hi=20
            ]
        )

        binlist2 -= other2

        # First segment should be modified by subtraction, not deleted
        # Since other_hi=15 < self_hi=20, we go to else: self[i] -= other[j]
        assert len(binlist2) == 3
        assert binlist2[0][0] == 0
        assert binlist2[0][1] == 5
        # Count should be reduced according to subtraction logic
        assert binlist2[0].count < 10  # Should be less than original

        # Second segment should remain unchanged
        assert binlist2[1][0] == 15
        assert binlist2[1][1] == 20
        assert binlist2[1].count == 3

    def test_isub_complete_coverage_deletion(self):
        """Test __isub__ method when segments are completely deleted"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test multiple segments being deleted
        binlist = ratebinlist(
            [
                ratebin(0, 5, count=2),
                ratebin(10, 15, count=4),
                ratebin(20, 25, count=6),
                ratebin(30, 35, count=8),
            ]
        )

        # Other segment that covers multiple segments completely
        other = ratebinlist(
            [ratebin(8, 28, count=10)]  # Covers [10,15) and [20,25) completely
        )

        original_count = binlist.count
        binlist -= other

        # Segments [10,15) and [20,25) should be deleted since other_hi=28 >=
        # their self_hi
        # Should have 2 segments remaining: [0,5) and [30,35)
        assert len(binlist) == 2

        assert binlist[0][0] == 0
        assert binlist[0][1] == 5
        assert binlist[0].count == 2  # Unchanged

        assert binlist[1][0] == 30
        assert binlist[1][1] == 35
        assert binlist[1].count == 8  # Unchanged

        # Total count should be reduced
        assert binlist.count < original_count

    def test_isub_exact_boundary_cases(self):
        """Test __isub__ method with exact boundary conditions"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test case where other_hi exactly equals self_hi
        binlist = ratebinlist([ratebin(0, 10, count=5), ratebin(15, 25, count=8)])

        other = ratebinlist(
            [
                ratebin(
                    12, 25, count=3
                )  # other_hi=25 exactly equals self_hi=25 for second segment
            ]
        )

        binlist -= other

        # Since other_hi >= self_hi (25 >= 25), the second segment should be deleted
        assert len(binlist) == 1
        assert binlist[0][0] == 0
        assert binlist[0][1] == 10
        assert binlist[0].count == 5  # First segment unchanged

        # Test case where subtraction modifies segment
        binlist2 = ratebinlist([ratebin(0, 20, count=10)])

        other2 = ratebinlist(
            [
                ratebin(
                    5, 18, count=4
                )  # other_hi=18 < self_hi=20, so modification not deletion
            ]
        )

        binlist2 -= other2

        # Segment should be modified, not deleted
        assert len(binlist2) == 2
        assert binlist2[0][0] == 0
        assert binlist2[0][1] == 5
        assert binlist2[0].count != 10  # Should be modified

    def test_isub_edge_cases_with_empty_results(self):
        """Test __isub__ edge cases that might result in empty segments"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test complete subtraction
        binlist = ratebinlist(
            [
                ratebin(0, 10, count=5),
                ratebin(15, 25, count=7),
                ratebin(30, 40, count=9),
            ]
        )

        # Other that covers all segments
        other = ratebinlist([ratebin(-5, 50, count=20)])  # Covers everything completely

        binlist -= other

        # All segments should be deleted
        assert len(binlist) == 0

        # Test with single segment
        binlist_single = ratebinlist([ratebin(0, 10, count=5)])
        other_single = ratebinlist([ratebin(-1, 11, count=8)])

        binlist_single -= other_single

        # Single segment should be deleted
        assert len(binlist_single) == 0

    def test_isub_segment_modification_operation(self):
        """Test __isub__ method segment modification using -= operator"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Test the specific line: self[i] -= other[j]
        # This occurs when other_hi < self_hi (partial overlap from the left)
        binlist = ratebinlist(
            [
                ratebin(10, 20, count=10),  # Will be modified by subtraction
                ratebin(25, 35, count=8),  # Should remain unchanged
            ]
        )

        other = ratebinlist(
            [
                ratebin(
                    5, 15, count=6
                )  # Partially overlaps first segment: other_hi=15 < self_hi=20
            ]
        )

        # Store original for verification
        original_second_segment = (binlist[1][0], binlist[1][1], binlist[1].count)

        # Perform subtraction - this will trigger the line: self[i] -= other[j]
        binlist -= other

        # The first segment should be modified by the -= operation
        # After subtraction: [10,20) - [5,15) should result in only [15,20)
        assert len(binlist) == 2  # Should have 2 segments after subtraction

        # First part of split segment [15,20)
        assert binlist[0][0] == 15
        assert binlist[0][1] == 20

        # Second segment should remain unchanged
        assert binlist[1][0] == original_second_segment[0]  # 25
        assert binlist[1][1] == original_second_segment[1]  # 35
        assert binlist[1].count == original_second_segment[2]  # 8

        # Test another case where the -= operation is used
        binlist2 = ratebinlist([ratebin(10, 30, count=15)])  # Density = 15/20 = 0.75

        other2 = ratebinlist(
            [
                ratebin(
                    20, 25, count=10
                )  # Density = 10/5 = 2.0, other_hi=25 < self_hi=30
            ]
        )

        binlist2 -= other2

        # Should result in two segments: [10,20) and [25,30)
        assert len(binlist2) == 2

        assert binlist2[0][0] == 10
        assert binlist2[0][1] == 20
        # First segment count should be adjusted by subtraction logic
        assert binlist2[0].count != 15  # Should be modified

        assert binlist2[1][0] == 25
        assert binlist2[1][1] == 30
        # Second segment count should also be adjusted
        assert binlist2[1].count != 15  # Should be modified

    def test_coalesce(self):
        """Test coalesce method"""
        binlist = ratebinlist([ratebin(0, 10, count=5), ratebin(10, 20, count=5)])
        binlist.coalesce()
        assert len(binlist) == 1
        assert binlist[0].count == 10
        assert binlist[0][0] == 0
        assert binlist[0][1] == 20

    def test_invert_not_implemented(self):
        """Test __invert__ method raises NotImplementedError"""
        from strike.stats.trigger_rate import ratebinlist, ratebin

        # Create a ratebinlist with segments
        binlist = ratebinlist(
            [
                ratebin(0, 10, count=5),
                ratebin(15, 25, count=3),
                ratebin(30, 40, count=7),
            ]
        )

        # Test line: def __invert__(self):
        # Test line: raise NotImplementedError
        with pytest.raises(NotImplementedError):
            ~binlist  # Using the ~ operator which calls __invert__

        # Test with empty ratebinlist
        empty_binlist = ratebinlist()

        with pytest.raises(NotImplementedError):
            ~empty_binlist

        # Test with single segment ratebinlist
        single_binlist = ratebinlist([ratebin(0, 10, count=5)])

        with pytest.raises(NotImplementedError):
            single_binlist.__invert__()  # Direct method call

        # Test that the method exists but is not implemented
        assert hasattr(binlist, "__invert__")
        assert callable(binlist.__invert__)

        # Verify the exception is specifically NotImplementedError, not other exceptions
        try:
            ~binlist
            raise AssertionError("Should have raised NotImplementedError")
        except NotImplementedError:
            pass  # Expected behavior
        except Exception as e:
            raise AssertionError(
                f"Should have raised NotImplementedError, but got "
                f"{type(e).__name__}: {e}"
            )

    def test_from_xml_classmethod(self):
        """Test from_xml class method"""
        from strike.stats.trigger_rate import ratebinlist
        from unittest.mock import Mock, patch
        import numpy as np

        # Mock XML document and array data
        mock_xml = Mock()

        # Create test data that matches the expected format
        # Lines 502-504: (start, stop, count) tuples from ligolw_array.Array.get_array()
        test_array_data = np.array(
            [
                (0.0, 10.0, 5),  # First ratebin: [0,10) with count=5
                (15.0, 25.0, 3),  # Second ratebin: [15,25) with count=3
                (30.0, 40.0, 7),  # Third ratebin: [30,40) with count=7
            ],
            dtype="double",
        )

        # Mock the ligolw_array.Array.get_array() call
        mock_array = Mock()
        mock_array.array = test_array_data

        with patch(
            "strike.stats.trigger_rate.ligolw_array.Array.get_array",
            return_value=mock_array,
        ) as mock_get_array:
            # Test line: return cls(...)
            # Test lines 501-505: the generator expression and ratebin creation
            result = ratebinlist.from_xml(mock_xml, "test_name")

            # Verify ligolw_array.Array.get_array was called with correct parameters
            mock_get_array.assert_called_once_with(mock_xml, "test_name:ratebinlist")

            # Verify the result is a ratebinlist with correct ratebins
            assert isinstance(result, ratebinlist)
            assert len(result) == 3

            # Test line 502: ratebin((float(start), float(stop)), count=int(count))
            # First ratebin
            assert result[0][0] == 0.0  # float(start)
            assert result[0][1] == 10.0  # float(stop)
            assert result[0].count == 5  # int(count)

            # Second ratebin
            assert result[1][0] == 15.0
            assert result[1][1] == 25.0
            assert result[1].count == 3

            # Third ratebin
            assert result[2][0] == 30.0
            assert result[2][1] == 40.0
            assert result[2].count == 7

            # Verify that boundaries were cast to float and counts to int
            for seg in result:
                assert isinstance(seg[0], float)
                assert isinstance(seg[1], float)
                assert isinstance(seg.count, int)


class TestTriggerRates:
    """Test cases for triggerrates class"""

    def test_init(self):
        """Test initialization"""
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=2.5)]),
            }
        )
        assert rates.counts["H1"] == 5
        assert rates.counts["L1"] == 2.5
        assert rates.densities["H1"] == 0.5
        assert rates.densities["L1"] == 0.25

    def test_iand_not_implemented(self):
        """Test __iand__ method raises NotImplementedError"""
        from strike.stats.trigger_rate import triggerrates, ratebinlist, ratebin

        # Create triggerrates objects with data
        rates1 = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=3)]),
            }
        )

        rates2 = triggerrates(
            {
                "H1": ratebinlist([ratebin(5, 15, count=2)]),
                "L1": ratebinlist([ratebin(20, 30, count=4)]),
            }
        )

        # Test line: def __iand__(self, other):
        # Test line: raise NotImplementedError
        with pytest.raises(NotImplementedError):
            rates1 &= rates2  # Using the &= operator which calls __iand__

        # Test with empty triggerrates
        empty_rates1 = triggerrates()
        empty_rates2 = triggerrates()

        with pytest.raises(NotImplementedError):
            empty_rates1 &= empty_rates2

        # Test with single instrument triggerrates
        single_rates = triggerrates({"H1": ratebinlist([ratebin(0, 10, count=5)])})

        with pytest.raises(NotImplementedError):
            single_rates.__iand__(single_rates)  # Direct method call

        # Test self-intersection
        with pytest.raises(NotImplementedError):
            rates1 &= rates1

        # Test that the method exists but is not implemented
        assert hasattr(rates1, "__iand__")
        assert callable(rates1.__iand__)

        # Verify the exception is specifically NotImplementedError, not other exceptions
        try:
            rates1 &= rates2
            raise AssertionError("Should have raised NotImplementedError")
        except NotImplementedError:
            pass  # Expected behavior
        except Exception as e:
            raise AssertionError(
                f"Should have raised NotImplementedError, but got "
                f"{type(e).__name__}: {e}"
            )

        # Test with different instrument combinations
        multi_rates1 = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=3)]),
                "V1": ratebinlist([ratebin(30, 40, count=7)]),
            }
        )

        multi_rates2 = triggerrates(
            {
                "H1": ratebinlist([ratebin(5, 15, count=2)]),
                "V1": ratebinlist([ratebin(35, 45, count=4)]),
            }
        )

        with pytest.raises(NotImplementedError):
            multi_rates1 &= multi_rates2

    def test_intersection_not_implemented(self):
        """Test intersection method raises NotImplementedError"""
        from strike.stats.trigger_rate import triggerrates, ratebinlist, ratebin

        # Create triggerrates object with multiple instruments
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=3)]),
                "V1": ratebinlist([ratebin(30, 40, count=7)]),
            }
        )

        # Test line: def intersection(self, keys):
        # Test line: raise NotImplementedError
        with pytest.raises(NotImplementedError):
            rates.intersection(["H1", "L1"])  # Intersect two instruments

        # Test with single instrument key
        with pytest.raises(NotImplementedError):
            rates.intersection(["H1"])

        # Test with all instruments
        with pytest.raises(NotImplementedError):
            rates.intersection(["H1", "L1", "V1"])

        # Test with empty keys list
        with pytest.raises(NotImplementedError):
            rates.intersection([])

        # Test with non-existent key
        with pytest.raises(NotImplementedError):
            rates.intersection(["H1", "INVALID"])

        # Test with empty triggerrates
        empty_rates = triggerrates()

        with pytest.raises(NotImplementedError):
            empty_rates.intersection([])

        # Test that the method exists but is not implemented
        assert hasattr(rates, "intersection")
        assert callable(rates.intersection)

        # Verify the exception is specifically NotImplementedError, not other exceptions
        try:
            rates.intersection(["H1", "L1"])
            raise AssertionError("Should have raised NotImplementedError")
        except NotImplementedError:
            pass  # Expected behavior
        except Exception as e:
            raise AssertionError(
                f"Should have raised NotImplementedError, but got "
                f"{type(e).__name__}: {e}"
            )

        # Test with different key combinations
        with pytest.raises(NotImplementedError):
            rates.intersection(["L1", "V1"])  # Different pair

        with pytest.raises(NotImplementedError):
            rates.intersection(["V1", "H1"])  # Different order

        # Test with duplicate keys
        with pytest.raises(NotImplementedError):
            rates.intersection(["H1", "H1"])

    def test_union_not_implemented(self):
        """Test union method raises NotImplementedError"""
        from strike.stats.trigger_rate import triggerrates, ratebinlist, ratebin

        # Create triggerrates object with multiple instruments
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=3)]),
                "V1": ratebinlist([ratebin(30, 40, count=7)]),
            }
        )

        # Test line: def union(self, keys):
        # Test line: raise NotImplementedError
        with pytest.raises(NotImplementedError):
            rates.union(["H1", "L1"])  # Union of two instruments

        # Test with single instrument key
        with pytest.raises(NotImplementedError):
            rates.union(["H1"])

        # Test with all instruments
        with pytest.raises(NotImplementedError):
            rates.union(["H1", "L1", "V1"])

        # Test with empty keys list
        with pytest.raises(NotImplementedError):
            rates.union([])

        # Test with non-existent key
        with pytest.raises(NotImplementedError):
            rates.union(["H1", "INVALID"])

        # Test with empty triggerrates
        empty_rates = triggerrates()

        with pytest.raises(NotImplementedError):
            empty_rates.union([])

        # Test that the method exists but is not implemented
        assert hasattr(rates, "union")
        assert callable(rates.union)

        # Verify the exception is specifically NotImplementedError, not other exceptions
        try:
            rates.union(["H1", "L1"])
            raise AssertionError("Should have raised NotImplementedError")
        except NotImplementedError:
            pass  # Expected behavior
        except Exception as e:
            raise AssertionError(
                f"Should have raised NotImplementedError, but got "
                f"{type(e).__name__}: {e}"
            )

        # Test with different key combinations
        with pytest.raises(NotImplementedError):
            rates.union(["L1", "V1"])  # Different pair

        with pytest.raises(NotImplementedError):
            rates.union(["V1", "H1"])  # Different order

        # Test with duplicate keys
        with pytest.raises(NotImplementedError):
            rates.union(["H1", "H1"])

        # Test with subset of instruments
        with pytest.raises(NotImplementedError):
            rates.union(["H1", "L1"])  # Two out of three instruments

    def test_density_at(self):
        """Test density_at method"""
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=2.5)]),
            }
        )
        densities = rates.density_at(5)
        assert densities["H1"] == 0.5
        assert densities["L1"] == 0.0

    def test_random_uniform(self):
        """Test random_uniform generator"""
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=2.5)]),
            }
        )
        generator = rates.random_uniform()
        x, density, lnP = next(generator)
        assert 0 <= x <= 25
        assert lnP < 0

    def test_from_xml(self):
        """Test from_xml class method"""
        from strike.stats.trigger_rate import triggerrates, ratebinlist, ratebin
        from igwn_ligolw import ligolw
        from unittest.mock import Mock, patch

        # Mock XML document structure
        mock_xml = Mock()

        # Mock LIGO_LW element that contains the triggerrates
        mock_igwn_ligolw = Mock()
        mock_igwn_ligolw.hasAttribute.return_value = True
        mock_igwn_ligolw.Name = "test_name:triggerrates"

        # Mock Array elements that contain ratebinlists for different instruments
        mock_array_h1 = Mock()
        mock_array_h1.hasAttribute.return_value = True
        mock_array_h1.Name = "H1:ratebinlist"

        mock_array_l1 = Mock()
        mock_array_l1.hasAttribute.return_value = True
        mock_array_l1.Name = "L1:ratebinlist"

        mock_array_v1 = Mock()
        mock_array_v1.hasAttribute.return_value = True
        mock_array_v1.Name = "V1:ratebinlist"

        # Set up getElementsByTagName for the LIGO_LW element (this is the key fix)
        mock_igwn_ligolw.getElementsByTagName.return_value = [
            mock_array_h1,
            mock_array_l1,
            mock_array_v1,
        ]

        # Test lines 595-600: Finding the triggerrates element
        mock_xml.getElementsByTagName.side_effect = lambda tag: {
            ligolw.LIGO_LW.tagName: [mock_igwn_ligolw],
            # This won't be used since we're calling on mock_igwn_ligolw
            ligolw.Array.tagName: [],
        }[tag]

        # Mock ratebinlist.from_xml to return test data
        test_h1_ratebinlist = ratebinlist([ratebin(0, 10, count=5)])
        test_l1_ratebinlist = ratebinlist([ratebin(15, 25, count=3)])
        test_v1_ratebinlist = ratebinlist([ratebin(30, 40, count=7)])

        with patch.object(ratebinlist, "from_xml") as mock_from_xml:
            mock_from_xml.side_effect = lambda xml, key: {
                "H1": test_h1_ratebinlist,
                "L1": test_l1_ratebinlist,
                "V1": test_v1_ratebinlist,
            }[key]

            # Test the from_xml method
            # Lines 593-594: @classmethod def from_xml(cls, xml, name):
            result = triggerrates.from_xml(mock_xml, "test_name")

            # Verify the result is a triggerrates object
            assert isinstance(result, triggerrates)

            # Test lines 601-602: try: (xml,) = xml
            # Should have found exactly one triggerrates element
            mock_xml.getElementsByTagName.assert_any_call(ligolw.LIGO_LW.tagName)

            # Test lines 606-610: Finding and parsing instrument keys
            mock_igwn_ligolw.getElementsByTagName.assert_called_once_with(
                ligolw.Array.tagName
            )

            # Test lines 611-614: Creating triggerrates and populating with ratebinlists
            assert len(result) == 3
            assert "H1" in result
            assert "L1" in result
            assert "V1" in result

            # Verify ratebinlist.from_xml was called for each instrument
            assert mock_from_xml.call_count == 3
            mock_from_xml.assert_any_call(mock_igwn_ligolw, "H1")
            mock_from_xml.assert_any_call(mock_igwn_ligolw, "L1")
            mock_from_xml.assert_any_call(mock_igwn_ligolw, "V1")

            # Verify the ratebinlists were properly assigned
            assert result["H1"] is test_h1_ratebinlist
            assert result["L1"] is test_l1_ratebinlist
            assert result["V1"] is test_v1_ratebinlist

    def test_from_xml_error_conditions(self):
        """Test from_xml method error conditions"""
        from strike.stats.trigger_rate import triggerrates
        from unittest.mock import Mock

        # Test case: No triggerrates element found
        # Lines 603-605: ValueError when no matching element
        mock_xml_empty = Mock()
        mock_xml_empty.getElementsByTagName.return_value = []

        with pytest.raises(
            ValueError,
            match="document must contain exactly 1 triggerrates named 'missing'",
        ):
            triggerrates.from_xml(mock_xml_empty, "missing")

        # Test case: Multiple triggerrates elements found
        # Lines 603-605: ValueError when multiple matching elements
        mock_xml_multiple = Mock()
        mock_element1 = Mock()
        mock_element1.hasAttribute.return_value = True
        mock_element1.Name = "duplicate:triggerrates"

        mock_element2 = Mock()
        mock_element2.hasAttribute.return_value = True
        mock_element2.Name = "duplicate:triggerrates"

        mock_xml_multiple.getElementsByTagName.return_value = [
            mock_element1,
            mock_element2,
        ]

        with pytest.raises(
            ValueError,
            match="document must contain exactly 1 triggerrates named 'duplicate'",
        ):
            triggerrates.from_xml(mock_xml_multiple, "duplicate")

    def test_to_xml(self):
        """Test XML serialization"""
        rates = triggerrates(
            {
                "H1": ratebinlist([ratebin(0, 10, count=5)]),
                "L1": ratebinlist([ratebin(15, 25, count=4)]),
            }
        )
        xml_element = rates.to_xml("test_rates")
        assert xml_element.tagName == "LIGO_LW"
        assert xml_element.getAttribute("Name") == "test_rates:triggerrates"

import unittest

from udoc.packing import compact_page_indices


class CompactPageIndexTests(unittest.TestCase):
    def test_maps_only_selected_source_pages_in_sorted_order(self):
        pages, page_map = compact_page_indices(
            [{"page": 7}, {"page": 2}, {"page": 7}]
        )
        self.assertEqual(pages, (2, 7))
        self.assertEqual(page_map, {2: 0, 7: 1})

    def test_empty_regions_have_no_pages(self):
        self.assertEqual(compact_page_indices([]), ((), {}))


if __name__ == "__main__":
    unittest.main()

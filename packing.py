"""Small page-index helpers for bounded document packing."""


def compact_page_indices(regions):
    """Return the source pages used by regions and their dense local indices."""
    pages = tuple(sorted({int(region["page"]) for region in regions}))
    return pages, {page: index for index, page in enumerate(pages)}

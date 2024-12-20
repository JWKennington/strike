"""Utilities for miscellaneous"""

# Copyright (C) 2024  Leo Tsukada

import math


def T050017_filename(instruments, description, seg, extension, path=None):
    """
    A function to generate a T050017 filename.
    """
    if not isinstance(instruments, str):
        instruments = "".join(sorted(list(instruments)))
    start, end = seg
    start = int(math.floor(start))
    try:
        duration = int(math.ceil(end)) - start
    # FIXME this is not a good way of handling this...
    except OverflowError:
        duration = 2000000000
    extension = extension.strip(".")
    if path is not None:
        return "%s/%s-%s-%d-%d.%s" % (
            path,
            instruments,
            description,
            start,
            duration,
            extension,
        )
    else:
        return "%s-%s-%d-%d.%s" % (instruments, description, start, duration, extension)

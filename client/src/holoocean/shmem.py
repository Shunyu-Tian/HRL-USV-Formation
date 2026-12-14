"""Shared memory with memory mapping"""

import ctypes
import mmap
import os
from functools import reduce

import numpy as np

from holoocean.exceptions import HoloOceanException


class Shmem:
    """Implementation of shared memory


    Args:
        name (:obj:`str`): Name the points to the beginning of the shared memory block
        shape (:obj:`int`): Shape of the memory block
        dtype (type, optional): data type of the shared memory. Defaults to np.float32
        uuid (:obj:`str`, optional): UUID of the memory block. Defaults to ""
    """

    _numpy_to_ctype = {
        np.float32: ctypes.c_float,
        np.uint8: ctypes.c_uint8,
        np.bool_: ctypes.c_bool,
        np.byte: ctypes.c_byte,
    }

    def __init__(self, name, shape, dtype=np.float32, uuid=""):
        self.shape = shape
        self.dtype = dtype
        size = reduce(lambda x, y: x * y, shape)
        size_bytes = np.dtype(dtype).itemsize * size

        self._mem_path = None
        self._mem_pointer = None
        if os.name == "nt":
            self._mem_path = "/HOLODECK_MEM" + uuid + "_" + name
            self._mem_pointer = mmap.mmap(0, size_bytes, self._mem_path)
        elif os.name == "posix":
            self._mem_path = "/dev/shm/HOLODECK_MEM" + uuid + "_" + name
            # No O_TRUNC: if this path already exists (e.g. the C++ engine already created and
            # is actively using it -- which, now that HoloOceanClient.malloc() embeds the buffer
            # size in `name` so a size change always gets a brand new name, should only happen
            # for a name genuinely shared by both sides at creation time, not a resize), O_TRUNC
            # would truncate it to zero length out from under whichever side opened it first,
            # before ftruncate() immediately below grows it back -- a real window in which the
            # *other* side's read/write of the file can SIGBUS. ftruncate() alone already resizes
            # to exactly size_bytes without that guaranteed-zero intermediate state. See
            # HoloOceanClient.malloc()'s docstring for more on why this matters.
            f = os.open(self._mem_path, os.O_CREAT | os.O_RDWR)
            self._mem_file = f
            os.ftruncate(f, size_bytes)
            os.fsync(f)

            # TODO - I think we are leaking a file object here. Unfortunately, we
            #        can't just .close() it since numpy acquires a reference to it
            #        below and I can't find a way to release it in __linux_unlink__()
            self._mem_pointer = mmap.mmap(f, size_bytes)
        else:
            raise HoloOceanException("Currently unsupported os: " + os.name)

        self.np_array = np.ndarray(
            shape,
            dtype=dtype,
            buffer=(Shmem._numpy_to_ctype[dtype] * size).from_buffer(self._mem_pointer),
        )

    def unlink(self):
        """unlinks the shared memory"""
        if os.name == "posix":
            self.__linux_unlink__()
        elif os.name == "nt":
            self.__windows_unlink__()
        else:
            raise HoloOceanException("Currently unsupported os: " + os.name)

    def __linux_unlink__(self):
        os.close(self._mem_file)
        # The engine unlinks its shared-memory segments on shutdown too, so whichever
        # side loses that race finds this one already gone -- not an error.
        try:
            os.remove(self._mem_path)
        except FileNotFoundError:
            pass

    def __windows_unlink__(self):
        pass

"""Pure Python cache indexing regression; no torch/model/CUDA initialization."""
import itertools
import types
import unittest

from loop_spec.comparison.inkling_incremental import (
    BranchNode, IncrementalLoopSpecExecutor, cache_token_row, clear_cache_rows,
    native_cache_token_axis, validate_kernel_page_stride,
)


class Row:
    def __init__(self, data=None, keys=(), values=None):
        self.data, self.keys, self.saved = data, list(keys), values
    @property
    def values(self):
        return list(self.saved) if self.saved is not None else [self.data[key] for key in self.keys]
    def clone(self): return Row(values=self.values)
    def copy_(self, other):
        for key, value in zip(self.keys, other.values, strict=True): self.data[key] = value
    def zero_(self):
        for key in self.keys: self.data[key] = 0


class Tensor4D:
    """A strided-view-independent index oracle backed by explicit coordinates."""
    ndim = 4
    def __init__(self, token_axis, block_size=3, heads=2, width=2):
        self.axis = token_axis
        self.shape = (2, block_size, heads, width) if token_axis == 1 else (2, heads, block_size, width)
        self.data = dict.fromkeys(itertools.product(*(range(x) for x in self.shape)), 0)
        for pos in range(2 * block_size):
            row = self.row(pos // block_size, pos % block_size)
            for j, key in enumerate(row.keys): self.data[key] = 100 * (pos + 1) + j
    def row(self, block, offset):
        if self.axis == 1:
            keys = [(block, offset, h, c) for h in range(self.shape[2]) for c in range(self.shape[3])]
        else:
            keys = [(block, h, offset, c) for h in range(self.shape[1]) for c in range(self.shape[3])]
        return Row(self.data, keys)
    def __getitem__(self, index):
        if len(index) == 2: return self.row(index[0], index[1])
        self.assert_full_slices(index)
        return self.row(index[0], index[2])
    @staticmethod
    def assert_full_slices(index):
        assert index[1] == slice(None) and index[3] == slice(None)
    def __setitem__(self, index, value):
        assert value == 0
        if len(index) == 2: blocks, offsets = index
        else:
            self.assert_full_slices(index)
            blocks, offsets = index[0], index[2]
        for b, offset in zip(blocks, offsets, strict=True): self.row(b, offset).zero_()


class CacheLayoutTests(unittest.TestCase):
    def test_native_contract_bhnc_attention_passcache_and_sconv(self):
        for conv in (False, True):
            owner = types.SimpleNamespace(prefix='owner', num_kv_heads=8, head_dim=128)
            if conv:
                owner.stream_ranges, owner.head_size = (), 256
            cache = types.SimpleNamespace(ndim=4, shape=(20384, 8, 64, 256))
            self.assertEqual(native_cache_token_axis(owner, cache, 64), 2)
            cache.shape = (20384, 64, 8, 256)
            with self.assertRaisesRegex(RuntimeError, 'BHNC'):
                native_cache_token_axis(owner, cache, 64)
        # Heads == block size must not make native logical axis ambiguous.
        owner = types.SimpleNamespace(prefix='equal', num_kv_heads=64, head_dim=128)
        cache = types.SimpleNamespace(ndim=4, shape=(3, 64, 64, 256))
        self.assertEqual(native_cache_token_axis(owner, cache, 64), 2)
        group = types.SimpleNamespace(kernel_block_size=16, kernel_block_stride=12,
                                      kv_cache_spec=types.SimpleNamespace(block_size=64))
        with self.assertRaisesRegex(RuntimeError, 'Interleaved'):
            validate_kernel_page_stride(group)

    def test_row_snapshot_hydration_and_suffix_drop_both_layouts(self):
        for axis in (1, 2):
            with self.subTest(token_axis=axis):
                tensor = Tensor4D(axis)
                before = [tensor.row(p // 3, p % 3).values for p in range(6)]
                executor = object.__new__(IncrementalLoopSpecExecutor)
                executor.entries = {'cache': ('cache', None, tensor, 3, 2, axis, None, None)}
                root = BranchNode(0, 10, 1)
                executor._snapshot(root, ['cache'], None)
                # Snapshot must be isolated from the writable native work page.
                cache_token_row(tensor, 3, axis, 1).zero_()
                self.assertEqual(root.rows['cache', None].values, before[1])
                child = BranchNode(1, 11, 2, root)
                executor._hydrate(child, ['cache'], None)
                self.assertEqual(tensor.row(0, 1).values, before[1])
                self.assertEqual(tensor.row(0, 2).values, [0, 0, 0, 0])
                # Rollback crosses a physical block boundary; every head/channel
                # before the cutoff must survive, every suffix cell must clear.
                cache_token_row(tensor, 3, axis, 2).copy_(Row(values=before[2]))
                clear_cache_rows(tensor, axis, [0, 1, 1, 1], [2, 0, 1, 2])
                self.assertEqual(tensor.row(0, 0).values, before[0])
                self.assertEqual(tensor.row(0, 1).values, before[1])
                for p in range(2, 6): self.assertEqual(tensor.row(p // 3, p % 3).values, [0, 0, 0, 0])


if __name__ == '__main__': unittest.main()

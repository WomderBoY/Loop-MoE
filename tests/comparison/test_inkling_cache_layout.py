"""Pure Python cache indexing regression; no torch/model/CUDA initialization."""
import itertools
import types
import unittest
from unittest.mock import patch
from loop_spec.comparison import inkling_incremental as incremental

from loop_spec.comparison.inkling_incremental import (
    BranchNode, IncrementalLoopSpecExecutor, cache_token_row, clear_cache_rows,
    native_cache_token_axis, validate_kernel_page_stride, reserve_group_pages,
    kernel_page_range, NativeB1CacheContext,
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
    def __init__(self, token_axis, block_size=3, heads=2, width=2, num_blocks=2):
        self.axis = token_axis
        self.shape = (num_blocks, block_size, heads, width) if token_axis == 1 else (num_blocks, heads, block_size, width)
        self.data = dict.fromkeys(itertools.product(*(range(x) for x in self.shape)), 0)
        for pos in range(num_blocks * block_size):
            row = self.row(pos // block_size, pos % block_size)
            for j, key in enumerate(row.keys): self.data[key] = 100 * (pos + 1) + j
    def row(self, block, offset):
        if self.axis == 1:
            keys = [(block, offset, h, c) for h in range(self.shape[2]) for c in range(self.shape[3])]
        else:
            keys = [(block, h, offset, c) for h in range(self.shape[1]) for c in range(self.shape[3])]
        return Row(self.data, keys)
    def __getitem__(self, index):
        if isinstance(index, slice):
            blocks = range(*index.indices(self.shape[0]))
            return Row(self.data, [key for key in self.data if key[0] in blocks])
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
                executor.cache = types.SimpleNamespace(page_ranges={'cache': {'kernel_base': 0}})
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


class SharedPagePoolTests(unittest.TestCase):
    def fixture(self):
        def group(gid):
            return types.SimpleNamespace(kv_cache_group_id=gid,
                                         kv_cache_spec=types.SimpleNamespace(block_size=4))
        groups = [[group(0), group(0)], [group(1)]]
        kv_groups = [types.SimpleNamespace(block_size=4, host_resident=False) for _ in range(2)]
        return groups, kv_groups

    def test_same_group_reuses_ids_different_groups_reserve_disjoint_ranges(self):
        groups, native = self.fixture()
        plans = reserve_group_pages(groups, native, capacity=6, num_blocks=5)
        self.assertEqual((plans[0]['manager_base'], plans[0]['manager_end']), (1, 3))
        self.assertEqual((plans[1]['manager_base'], plans[1]['manager_end']), (3, 5))
        # Manager 4-token pages viewed as 2-token kernel pages need exact
        # translation of physical IDs as well as token-slot addresses.
        pages = kernel_page_range(plans[1], kernel_size=2, capacity=6)
        self.assertEqual((pages['kernel_base'], pages['kernel_end']), (6, 9))
        self.assertEqual(pages['kernel_base'] * 2 + 5, 17)
        with self.assertRaisesRegex(RuntimeError, 'pool capacity insufficient'):
            reserve_group_pages(groups, native, capacity=6, num_blocks=4)
        groups[0][0].kv_cache_group_id = 1
        with self.assertRaisesRegex(RuntimeError, 'group IDs disagree'):
            reserve_group_pages(groups, native, capacity=6, num_blocks=10)

    def test_aliased_group_views_reset_write_snapshot_restore_and_rollback(self):
        # Both group views deliberately alias exactly the same backing bytes,
        # as KVCacheTensor overlay permits. Per-group physical IDs must isolate.
        for axis in (1, 2):
            with self.subTest(axis=axis):
                tensor = Tensor4D(axis, block_size=2, num_blocks=5)
                ctx = object.__new__(NativeB1CacheContext)
                ctx.capacity = 4
                ctx.page_ranges = {'a': {'kernel_base': 1, 'kernel_end': 3},
                                   'b': {'kernel_base': 3, 'kernel_end': 5}}
                ctx.entries = [(n, None, tensor, 2, 2, axis, None, None) for n in ('a', 'b')]
                null_before = tensor[0:1].values
                # Use the actual reset implementation without its torch-only
                # inference decorator: operations here are CPU coordinate views.
                NativeB1CacheContext.reset.__wrapped__(ctx)
                self.assertEqual(tensor[0:1].values, null_before)
                row_a = cache_token_row(tensor, 2, axis, 0, base_block=1)
                row_b = cache_token_row(tensor, 2, axis, 0, base_block=3)
                row_a.copy_(Row(values=[11, 12, 13, 14]))
                row_b.copy_(Row(values=[21, 22, 23, 24]))
                self.assertEqual(row_a.values, [11, 12, 13, 14])
                saved = NativeB1CacheContext.snapshot_prefix.__wrapped__(ctx, 2)
                self.assertEqual(saved['a']['kernel_base'], 1)
                self.assertEqual(saved['b']['kernel_base'], 3)
                row_a.zero_()
                self.assertEqual(row_b.values, [21, 22, 23, 24])
                NativeB1CacheContext.restore_prefix.__wrapped__(ctx, saved)
                self.assertEqual(row_a.values, [11, 12, 13, 14])
                self.assertEqual(row_b.values, [21, 22, 23, 24])
                # Rollback only a's reserved suffix; b must remain untouched.
                clear_cache_rows(tensor, axis, [1, 2, 2], [1, 0, 1])
                self.assertEqual(row_a.values, [11, 12, 13, 14])
                self.assertEqual(row_b.values, [21, 22, 23, 24])
                saved['a']['kernel_base'] = 0
                with self.assertRaisesRegex(RuntimeError, 'physical page range differs'):
                    NativeB1CacheContext.restore_prefix.__wrapped__(ctx, saved)


class LoopSpecConstructionTests(unittest.TestCase):
    def test_role_lookup_uses_native_attn_module_not_attention_method(self):
        layers=[]; entries=[]
        for i in range(4):
            names=[f'layer{i}.attn.pass{p}' for p in range(3)]
            conv=[types.SimpleNamespace(prefix=f'layer{i}.conv.pass{p}') for p in range(3)]
            attn=types.SimpleNamespace(_pass_cache=lambda p, names=names:(names[p],None))
            layers.append(types.SimpleNamespace(attn=attn,attention=lambda *a:None,conv_states=conv))
            entries.extend((name,None,None,None,None,None,None,None) for name in names+[c.prefix for c in conv])
        model=types.SimpleNamespace(loop_core=range(1,3),layers=layers)
        runner=types.SimpleNamespace(model=types.SimpleNamespace(model=model),device='cpu')
        pipeline=types.SimpleNamespace(PipelineSchedule=lambda *a:types.SimpleNamespace())
        with patch.object(incremental,'InklingRecurrentPrimitives',return_value=types.SimpleNamespace(total_depth=3)),\
             patch.object(incremental,'NativeB1CacheContext',return_value=types.SimpleNamespace(entries=entries)),\
             patch.object(IncrementalLoopSpecExecutor,'_prefill',return_value=7):
            executor=IncrementalLoopSpecExecutor(runner,pipeline,[1,2])
        self.assertEqual(executor.first,7)
        self.assertEqual(executor.role_names['pre',0],['layer0.attn.pass0','layer0.conv.pass0'])
        self.assertEqual(executor.role_names['core',2],['layer1.attn.pass2','layer1.conv.pass2','layer2.attn.pass2','layer2.conv.pass2'])
        self.assertEqual(executor.role_names['post',0],['layer3.attn.pass0','layer3.conv.pass0'])


if __name__ == '__main__': unittest.main()

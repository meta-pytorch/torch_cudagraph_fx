# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import expecttest
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch_cudagraph_fx import (
    cgfx_compile,
    CompiledFunction,
    make_cudagraph_fx,
    SchedulePlan,
)
from torch_cudagraph_fx._metadata import node_fx_id
from utils import requires_gpus

WORLD_SIZE = 2


@pytest.fixture
def _fake_pg() -> Iterator[None]:
    torch.cuda.set_device(0)
    if dist.is_initialized():
        dist.destroy_process_group()
    dist.init_process_group(
        backend="fake",
        rank=0,
        world_size=WORLD_SIZE,
        store=FakeStore(),
    )
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@requires_gpus(1)
def test_move_gather_and_wait(_fake_pg: None) -> None:
    mesh = init_device_mesh("cuda", (WORLD_SIZE,))

    def step(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = x.sin()
        sharded = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        independent = x.cos()
        gathered = sharded.redistribute(placements=[Replicate()])
        independent = independent.neg()
        local.zero_()
        return gathered.to_local(), independent

    def schedule(plan: SchedulePlan) -> None:
        fwd = plan.indexed_graph.fwd
        unsafe = SchedulePlan(plan.indexed_graph)
        unsafe.move(fwd.wait_tensor, after=fwd.zero_)
        with pytest.raises(
            ValueError,
            match="across fwd.zero_: the collective input must stay unchanged until its wait",
        ):
            unsafe.apply()
        plan.move(fwd.all_gather_into_tensor, before=fwd.cos)
        plan.move(fwd.wait_tensor, after=fwd.neg)

    x = torch.arange(256, dtype=torch.float32, device="cuda")
    compiled = cast(
        "CompiledFunction[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
        cgfx_compile(step, schedule=schedule),
    )
    for i in range(3):
        inputs = x + i
        gathered, independent = compiled(inputs)
        assert gathered.shape == (WORLD_SIZE * inputs.numel(),)
        torch.testing.assert_close(independent, -inputs.cos(), rtol=0, atol=0)
    ordering = {
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        torch.ops.aten.cos.default,
        torch.ops.aten.neg.default,
        torch.ops._c10d_functional.wait_tensor.default,
        torch.ops.aten.zero_.default,
    }
    expecttest.TestCase().assertExpectedInline(
        "\n".join(
            n.name for n in compiled.graph_module.graph.nodes if n.target in ordering
        ),
        """\
all_gather_into_tensor_default
cos_default
neg_default
wait_tensor_default
zero__default""",
        skip=1,
    )


@requires_gpus(1)
def test_all_reduce_traces_collective(_fake_pg: None) -> None:
    def step(x: torch.Tensor) -> tuple[torch.Tensor]:
        work = dist.all_reduce(x, async_op=True)
        work.wait()
        return (x,)

    x = torch.full((8,), 1.0, device="cuda")
    fx_trace = make_cudagraph_fx(step)(x)
    (got,) = fx_trace.replay(x.clone())

    expecttest.TestCase().assertExpectedInline(
        fx_trace.print_readable(print_output=False),
        """\
class GraphModule(torch.nn.Module):
    def forward(self, arg_0):
        _constant_0 = self._constant_0
        _constant_1 = self._constant_1
        # stream 0
        allreduce__default = torch.ops.c10d.allreduce_.default([arg_0], _constant_0, _constant_1, None);  arg_0 = _constant_0 = _constant_1 = None
        getitem = allreduce__default[0];  allreduce__default = None
        getitem_1 = getitem[0];  getitem = None
        return (getitem_1,)""",
        skip=1,
    )
    assert got.is_cuda

    nodes = list(fx_trace.graph.nodes)[:-1]
    assert [node_fx_id(node) for node in nodes] == list(range(len(nodes)))


@requires_gpus(1)
def test_reduce_scatter_traces_collective(_fake_pg: None) -> None:
    def step(x: torch.Tensor) -> tuple[torch.Tensor]:
        out = torch.empty(8, device="cuda")
        work = dist.reduce_scatter_tensor(out, x, async_op=True)
        work.wait()
        return (out,)

    x = torch.arange(16.0, device="cuda")
    fx_trace = make_cudagraph_fx(step)(x)
    (got,) = fx_trace.replay(x.clone())

    expecttest.TestCase().assertExpectedInline(
        fx_trace.print_readable(print_output=False),
        """\
class GraphModule(torch.nn.Module):
    def forward(self, arg_0):
        # stream 0
        empty_memory_format = torch.ops.aten.empty.memory_format([8], device = device(type='cuda'), pin_memory = False)
        _constant_0 = self._constant_0
        _constant_1 = self._constant_1
        # stream 0
        _reduce_scatter_base__default = torch.ops.c10d._reduce_scatter_base_.default(empty_memory_format, arg_0, _constant_0, _constant_1);  empty_memory_format = arg_0 = _constant_0 = _constant_1 = None
        getitem = _reduce_scatter_base__default[0];  _reduce_scatter_base__default = None
        return (getitem,)""",
        skip=1,
    )
    assert got.is_cuda


@requires_gpus(1)
def test_all_gather_traces_collective(_fake_pg: None) -> None:
    def step(x: torch.Tensor) -> tuple[torch.Tensor]:
        out = torch.empty(16, device="cuda")
        work = dist.all_gather_into_tensor(out, x, async_op=True)
        work.wait()
        return (out,)

    x = torch.arange(8.0, device="cuda")
    fx_trace = make_cudagraph_fx(step)(x)
    (got,) = fx_trace.replay(x.clone())

    expecttest.TestCase().assertExpectedInline(
        fx_trace.print_readable(print_output=False),
        """\
class GraphModule(torch.nn.Module):
    def forward(self, arg_0):
        # stream 0
        empty_memory_format = torch.ops.aten.empty.memory_format([16], device = device(type='cuda'), pin_memory = False)
        _constant_0 = self._constant_0
        # stream 0
        _allgather_base__default = torch.ops.c10d._allgather_base_.default(empty_memory_format, arg_0, _constant_0);  empty_memory_format = arg_0 = _constant_0 = None
        getitem = _allgather_base__default[0];  _allgather_base__default = None
        return (getitem,)""",
        skip=1,
    )
    assert got.is_cuda

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import operator
import re
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

import expecttest
import pytest
import torch
import torch.fx as fx
from torch._higher_order_ops.flex_attention import flex_attention
from torch._higher_order_ops.invoke_subgraph import invoke_subgraph
from torch_cudagraph_fx import (
    cgfx_compile,
    CompiledFunction,
    custom_op,
    delegate_op,
    IndexedGraph,
    make_cudagraph_fx,
    SchedulePlan,
)
from torch_cudagraph_fx._export_json import export_graph
from torch_cudagraph_fx._interpreter import CudaGraphFxInterpreter
from torch_cudagraph_fx._metadata import (
    CUDAGRAPH_FX_METADATA_KEY,
    FX_NODE_ANNOTATION_KEY,
    node_autograd_meta,
    node_fx_id,
    node_metadata,
    node_stream,
)
from torch_cudagraph_fx._schedule import _wait_with_inputs, is_barrier, is_delegable
from utils import requires_gpus


@torch.library.custom_op("cgfx_schedule_library_test::scale", mutates_args=())
def _scale_impl(x: torch.Tensor, factor: float) -> torch.Tensor:
    return x * factor


_scale = torch.ops.cgfx_schedule_library_test.scale.default


class Layer(torch.nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(16, 16, bias=False)
        self.scale = torch.nn.Parameter(torch.ones(16))
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(x)) * self.scale * self.factor + x


class Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(0.5), Layer(0.25)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _trace() -> tuple:
    model = Model().cuda()
    params = list(model.parameters())

    def step(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        loss = model(x).square().sum()
        return (loss, *torch.autograd.grad(loss, params))

    x = torch.randn(8, 16, device="cuda")
    return make_cudagraph_fx(step)(x), x


def _regions(gm: fx.GraphModule) -> dict[str, fx.Node]:
    return {n.args[0]: n for n in gm.graph.nodes if n.target is delegate_op}


def _index(graph: fx.Graph) -> IndexedGraph:
    for i, node in enumerate(graph.nodes):
        node.meta[CUDAGRAPH_FX_METADATA_KEY] = {
            "fx_node_id": i,
            "execution": {"stream": 0},
            "autograd": {"phase": "forward"},
            "tensor": {"storage_id": i},
        }
    return IndexedGraph(fx.GraphModule({}, graph))


def _trace_alias_and_overwrite() -> IndexedGraph:
    def step(x):
        view = torch.ops.aten.alias.default(x)
        sine = view.sin()
        cosine = x.cos()
        x.zero_()
        return sine, cosine

    return make_cudagraph_fx(step)(torch.randn(8, device="cuda")).indexed_graph


class TestCudaGraphFxSchedule(expecttest.TestCase):
    @requires_gpus(1)
    def test_move_order_and_hazards(self) -> None:
        ig = _trace_alias_and_overwrite()
        plan = SchedulePlan(ig)
        plan.move(ig.fwd.sin, before=ig.fwd.alias)
        with self.assertRaisesRegex(
            ValueError, "across fwd.alias: the consumer needs its producer"
        ):
            plan.apply()
        plan = SchedulePlan(ig)
        plan.move(ig.fwd.sin, after=ig.fwd.zero_)
        with self.assertRaisesRegex(
            ValueError, "across fwd.zero_: the operators access the same storage"
        ):
            plan.apply()

        plan = SchedulePlan(ig)
        plan.move(ig.fwd.cos, before=ig.fwd.sin)
        self.assertExpectedInline(
            str([n.name for n in plan.apply().graph_module.graph.nodes]),
            "['arg_0', 'alias_default', 'cos_default', 'sin_default', 'zero__default', 'output']",
        )
        plan.move(ig.fwd.cos, after=ig.fwd.sin)
        self.assertExpectedInline(
            str([n.name for n in plan.apply().graph_module.graph.nodes]),
            "['arg_0', 'alias_default', 'sin_default', 'cos_default', 'zero__default', 'output']",
        )
        with self.assertRaisesRegex(ValueError, "exactly one"):
            plan.move(ig.fwd.sin, before=ig.fwd.alias, after=ig.fwd.cos)

    @requires_gpus(1)
    def test_stream_waits_before_aliased_overwrite(self) -> None:
        ig = _trace_alias_and_overwrite()
        plan = SchedulePlan(ig)
        branch = plan.assign_stream(ig.fwd.sin, stream="stats")
        plan.join(branch, before=ig.fwd.zero_)
        scheduled = plan.apply()
        self.assertExpectedInline(
            "\n".join(
                f"{n.name} {node_stream(n)}"
                for n in scheduled.graph_module.graph.nodes
                if n.op == "call_function"
            ),
            """\
alias_default 0
new_event_default 0
record_event_default 0
wait_event_default 1
sin_default 1
new_event_default_1 1
record_event_default_1 1
cos_default 0
_wait_with_inputs 0
zero__default 0""",
        )
        assert node_stream(ig.resolve(ig.fwd.sin)[0].node) == 0
        plan.delegate("both", [ig.fwd.sin, ig.fwd.cos])
        with self.assertRaisesRegex(ValueError, "conflicting stream assignments"):
            plan.apply()

    @requires_gpus(1)
    def test_explicit_branch_overlaps_mm_and_joins_before_add(self) -> None:
        def step(x, weight):
            product = torch.mm(x, weight)
            sine = x.sin()
            return sine + product

        def schedule(plan):
            fwd = plan.indexed_graph.fwd
            plan.move(fwd.sin, before=fwd.mm)
            branch = plan.assign_stream(fwd.sin, stream="stats")
            plan.join(branch, before=fwd.add)

        compiled = cast(
            "CompiledFunction[[torch.Tensor, torch.Tensor], torch.Tensor]",
            cgfx_compile(step, schedule=schedule),
        )
        weight = torch.randn(32, 32, device="cuda")
        for _ in range(3):
            x = torch.randn_like(weight)
            torch.testing.assert_close(
                compiled(x, weight), step(x, weight), rtol=0, atol=0
            )
        self.assertExpectedInline(
            "\n".join(
                f"{n.name} {node_stream(n)}"
                for n in compiled.graph_module.graph.nodes
                if n.op == "call_function"
            ),
            """\
new_event_default 0
record_event_default 0
wait_event_default 1
sin_default 1
new_event_default_1 1
record_event_default_1 1
mm_default 0
_wait_with_inputs 0
add_tensor 0""",
        )

    @requires_gpus(1)
    def test_join_rejects_a_late_alias_write(self) -> None:
        ig = _trace_alias_and_overwrite()
        plan = SchedulePlan(ig)
        branch = plan.assign_stream(ig.fwd.sin, stream="stats")
        plan.join(branch)
        with self.assertRaisesRegex(ValueError, "must be before fwd.zero_: .*storage"):
            plan.apply()

    @requires_gpus(1)
    def test_join_rejects_a_read_of_storage_written_through_a_view(self) -> None:
        def step(x):
            torch.ops.aten.alias.default(x).zero_()
            return x.cos()

        ig = make_cudagraph_fx(step)(torch.randn(8, device="cuda")).indexed_graph
        plan = SchedulePlan(ig)
        branch = plan.assign_stream(ig.fwd.zero_, stream="side")
        plan.join(branch)
        with self.assertRaisesRegex(ValueError, "must be before fwd.cos: .*storage"):
            plan.apply()

    def test_branch_must_be_contiguous_and_joined_once(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        neg = graph.call_function(torch.ops.aten.neg.default, (sine,))
        graph.output((cosine, neg))
        ig = _index(graph)
        fwd = ig.fwd

        plan = SchedulePlan(ig)
        branch = plan.assign_stream([fwd.sin, fwd.neg], stream="stats")
        plan.join(branch)
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            plan.apply()

        plan = SchedulePlan(ig)
        branch = plan.assign_stream(fwd.sin, stream="stats")
        with self.assertRaisesRegex(ValueError, "needs an explicit join"):
            plan.apply()
        with self.assertRaisesRegex(ValueError, "not recorded by this plan"):
            SchedulePlan(ig).join(branch)
        plan.join(branch, before=fwd.neg)
        plan.join(branch, before=fwd.neg)
        with self.assertRaisesRegex(ValueError, "joined more than once"):
            plan.apply()

        plan = SchedulePlan(ig)
        branch = plan.assign_stream(fwd.neg, stream="stats")
        plan.join(branch, before=fwd.cos)
        with self.assertRaisesRegex(ValueError, "must follow the entire block"):
            plan.apply()

        plan = SchedulePlan(ig)
        branch = plan.assign_stream([fwd.sin, fwd.cos], stream="stats")
        plan.join(branch)
        with self.assertRaisesRegex(ValueError, "must be before fwd.neg: .*consumes"):
            plan.apply()

    def test_join_is_validated_after_later_moves(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        neg = graph.call_function(torch.ops.aten.neg.default, (sine,))
        graph.output((neg, cosine))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        branch = plan.assign_stream(ig.fwd.sin, stream="stats")
        plan.join(branch, before=ig.fwd.cos)
        scheduled = plan.apply()
        (cosine,) = scheduled.resolve(scheduled.fwd.cos)
        assert cosine.node.prev.target is _wait_with_inputs
        plan.move(ig.fwd.cos, after=ig.fwd.neg)
        with self.assertRaisesRegex(ValueError, "must be before fwd.neg: .*consumes"):
            plan.apply()

    def test_join_tracks_delegate_anchor_and_contiguous_block(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        neg = graph.call_function(torch.ops.aten.neg.default, (sine,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        total = graph.call_function(torch.ops.aten.add.Tensor, (neg, cosine))
        tail = graph.call_function(torch.ops.aten.abs.default, (total,))
        graph.output(tail)
        ig = _index(graph)
        plan = SchedulePlan(ig)
        branch = plan.assign_stream([ig.fwd.sin, ig.fwd.neg], stream="stats")
        plan.join(branch, before=ig.fwd.add)
        plan.delegate("consumer", [ig.fwd.add, ig.fwd.abs])
        for _ in range(2):
            scheduled = plan.apply().graph_module
            self.assertExpectedInline(
                "\n".join(
                    f"{n.name} {node_stream(n)}"
                    for n in scheduled.graph.nodes
                    if n.op == "call_function"
                ),
                """\
new_event_default 0
record_event_default 0
wait_event_default 1
sin_default 1
neg_default 1
new_event_default_1 1
record_event_default_1 1
cos_default 0
_wait_with_inputs 0
delegate_op 0
getitem 0""",
            )
        assert node_stream(sine) == node_stream(neg) == 0

    def test_two_branches_join_the_same_anchor(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        total = graph.call_function(torch.ops.aten.add.Tensor, (sine, cosine))
        graph.output(total)
        ig = _index(graph)
        for second_stream, expected_stream in (("left", 1), ("right", 2)):
            with self.subTest(second_stream=second_stream):
                plan = SchedulePlan(ig)
                first = plan.assign_stream(ig.fwd.sin, stream="left")
                second = plan.assign_stream(ig.fwd.cos, stream=second_stream)
                plan.join(second, before=ig.fwd.add)
                plan.join(first, before=ig.fwd.add)
                nodes = list(plan.apply().graph_module.graph.nodes)
                add = next(n for n in nodes if n.target is torch.ops.aten.add.Tensor)
                waits = [add.prev.prev, add.prev]
                done_streams = []
                for wait in waits:
                    assert wait.target is _wait_with_inputs and node_stream(wait) == 0
                    done = wait.args[0]
                    assert isinstance(done, fx.Node)
                    done_streams.append(node_stream(done))
                assert done_streams == [expected_stream, 1]
                assert waits[0].args[0] is not waits[1].args[0]
                assert (
                    len(
                        [
                            n
                            for n in nodes
                            if n.target
                            is torch.ops.torch_cudagraph_fx.new_event.default
                        ]
                    )
                    == 4
                )

        plan = SchedulePlan(ig)
        first = plan.assign_stream(ig.fwd.sin, stream="left")
        second = plan.assign_stream(ig.fwd.cos, stream="right")
        plan.join(first, before=ig.fwd.cos)
        plan.join(second, before=ig.fwd.add)
        with self.assertRaisesRegex(ValueError, "anchor on the original stream"):
            plan.apply()

    def test_stream_assignment_and_delegation_follow_declaration_order(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        graph.output((sine, cosine))
        ig = _index(graph)
        ops = [ig.fwd.sin, ig.fwd.cos]

        plan = SchedulePlan(ig)
        plan.assign_stream(ig.fwd.sin, stream="side")
        plan.delegate("pair", ops)
        plan.assign_stream(ig.fwd.cos, stream="side")
        with self.assertRaisesRegex(ValueError, "conflicting stream assignments"):
            plan.apply()

        plan = SchedulePlan(ig)
        branch = plan.assign_stream(ops, stream="side")
        plan.join(branch)
        plan.delegate("pair", ops)
        assert node_stream(_regions(plan.apply().graph_module)["pair_0"]) == 1

        plan = SchedulePlan(ig)
        plan.delegate("pair", ops)
        branch = plan.assign_stream(ops, stream="side")
        plan.join(branch)
        for _ in range(2):
            assert node_stream(_regions(plan.apply().graph_module)["pair_0"]) == 1
        assert node_stream(sine) == node_stream(cosine) == 0

        plan = SchedulePlan(ig)
        plan.delegate("pair", ops)
        plan.assign_stream(ig.fwd.sin, stream="side")
        with self.assertRaisesRegex(ValueError, "assign pair_0 as a unit"):
            plan.apply()

        plan = SchedulePlan(ig)
        region = plan.delegate("sine", [ig.fwd.sin])
        plan.assign_stream(region, stream="side")
        plan.move(region, after=ig.fwd.cos)
        with self.assertRaisesRegex(ValueError, "same stream and graph"):
            plan.apply()

    def test_delegate_handle_belongs_to_the_recording_plan(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        sine = graph.call_function(torch.ops.aten.sin.default, (x,))
        graph.output(sine)
        ig = _index(graph)
        first = SchedulePlan(ig)
        other = SchedulePlan(ig)
        region = first.delegate("sine", [ig.fwd.sin])
        other.delegate("sine", [ig.fwd.sin])

        with self.assertRaisesRegex(
            ValueError, "sine_0.*was not recorded by this plan"
        ):
            other.assign_stream(region, stream="side")
        with self.assertRaisesRegex(
            ValueError, "sine_0.*was not recorded by this plan"
        ):
            other.move(ig.fwd.sin, before=region)

    def test_move_preserves_rng_order_and_event_boundaries(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        random = torch.ops.aten.rand_like.default
        first = graph.call_function(random, (x,))
        second = graph.call_function(random, (x,))
        event = graph.call_function(torch.ops.torch_cudagraph_fx.new_event.default)
        graph.call_function(torch.ops.torch_cudagraph_fx.record_event.default, (event,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (x,))
        graph.output((first, second, cosine))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.move(ig.fwd.rand_like[1], before=ig.fwd.rand_like[0])
        with self.assertRaisesRegex(
            ValueError, "both operators advance the same RNG state"
        ):
            plan.apply()
        plan = SchedulePlan(ig)
        plan.move(ig.fwd.cos, after=ig.fwd.new_event)
        with self.assertRaisesRegex(
            ValueError, "across fwd.record_event: the event orders work on its stream"
        ):
            plan.apply()

    def test_assign_stream_reports_first_invalid_target(self) -> None:
        graph = fx.Graph()
        event = graph.call_function(torch.ops.torch_cudagraph_fx.new_event.default)
        graph.call_function(torch.ops.torch_cudagraph_fx.record_event.default, (event,))
        graph.output(())
        ig = _index(graph)
        for first, second in (
            ("new_event", "record_event"),
            ("record_event", "new_event"),
        ):
            with self.subTest(first=first):
                plan = SchedulePlan(ig)
                plan.assign_stream([ig.fwd[first], ig.fwd[second]], stream="side")
                with self.assertRaisesRegex(ValueError, rf"cannot place fwd\.{first}:"):
                    plan.apply()

    @requires_gpus(1)
    def test_move_and_assign_a_delegate_call(self) -> None:
        def step(x):
            first = x.sin()
            independent = x.cos()
            stats = first.square()
            return independent + stats + first

        def schedule(plan):
            fwd = plan.indexed_graph.fwd
            stats = plan.delegate("stats", [fwd.sin, fwd.pow])
            plan.move(stats, before=fwd.cos)
            branch = plan.assign_stream(stats, stream="stats")
            plan.join(branch, before=fwd.add[0])

        compiled = cast(
            "CompiledFunction[[torch.Tensor], torch.Tensor]",
            cgfx_compile(step, schedule=schedule),
        )
        for _ in range(3):
            x = torch.randn(8192, device="cuda")
            torch.testing.assert_close(compiled(x), step(x), rtol=0, atol=0)
        call = _regions(compiled.graph_module)["stats_0"]
        assert node_stream(call) == 1
        (cosine,) = compiled.graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.cos.default
        )
        assert call < cosine

    @requires_gpus(1)
    def test_delegate_layers_and_replay_identically(self) -> None:
        trace, x = _trace()
        ig = trace.indexed_graph
        plan = SchedulePlan(ig)
        for i in ig.fwd.layers:
            for name, phase in (("fwd", ig.fwd), ("bwd", ig.bwd)):
                plan.delegate(f"{name}_layer", [phase.layers[i]])
        scheduled = plan.apply()
        gm = scheduled.graph_module

        regions = _regions(gm)
        self.assertExpectedInline(
            str(sorted(regions)),
            "['bwd_layer_1', 'bwd_layer_3', 'fwd_layer_0', 'fwd_layer_2']",
        )
        delegated = {
            node_fx_id(op.node) for op in scheduled.resolve(scheduled.delegate)
        }
        for scope in (ig.fwd.layers, ig.bwd.layers):
            for op in ig.resolve(scope):
                assert node_metadata(op.node)["fx_node_id"] in delegated, op

        expected = trace.replay(x)
        with torch.no_grad():
            got = CudaGraphFxInterpreter(gm).run(x)
        assert len(got) == len(expected)
        for g, e in zip(got, expected):
            torch.testing.assert_close(g, e, rtol=0, atol=0)

    @requires_gpus(1)
    def test_delegated_regions_take_constants_as_call_arguments(self) -> None:
        trace, _ = _trace()
        ig = trace.indexed_graph
        plan = SchedulePlan(ig)
        for i in ig.fwd.layers:
            layer = ig.fwd.layers[i]
            plan.delegate(
                "tail",
                [layer.tanh, layer.detach, layer.mul, layer.add],
            )
        regions = _regions(plan.apply().graph_module)
        first, second = (regions[f"tail_{i}"] for i in ("0", "1"))
        gm = first.graph.owning_module
        assert gm.get_submodule("tail_0").code == gm.get_submodule("tail_1").code
        assert (first.args[-1], second.args[-1]) == (0.5, 0.25)
        assert first.users and all(u.target is operator.getitem for u in first.users)

    @requires_gpus(1)
    def test_region_must_be_outlinable(self) -> None:
        trace, _ = _trace()
        ig = trace.indexed_graph
        plan = SchedulePlan(ig)
        layer = ig.fwd.layers[0]
        plan.delegate("layer_0", [layer.proj.t, layer.tanh])
        # proj.t feeds mm, whose result tanh consumes.
        with pytest.raises(
            ValueError,
            match=re.escape(
                "fwd.layers[0].proj.mm is missing from the region; add it to form a "
                "valid region (fwd.layers[0].proj.t -> fwd.layers[0].proj.mm -> "
                "fwd.layers[0].tanh)"
            ),
        ):
            plan.apply().graph_module

    @requires_gpus(1)
    def test_delegated_custom_operator_keeps_its_traced_return(self) -> None:
        @custom_op("cgfx_schedule_test::double")
        def double(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        def fn(x: torch.Tensor) -> tuple[torch.Tensor]:
            return (double(x) + 1,)

        x = torch.randn(4, 8, device="cuda")
        trace = make_cudagraph_fx(fn)(x)
        ig = trace.indexed_graph
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.fwd])
        plan = SchedulePlan(plan.apply())
        plan.delegate("inner", [plan.indexed_graph.delegate.region_0.double])
        gm = plan.apply().graph_module
        # The traced operator returns a flat list that the graph indexes; the torch
        # op registered under its name returns the tensor itself.
        with torch.no_grad():
            (got,) = CudaGraphFxInterpreter(gm).run(x)
        (expected,) = trace.replay(x)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    @requires_gpus(1)
    def test_replay_annotations_do_not_require_trace_ids(self) -> None:
        x = torch.randn(4, device="cuda")
        trace = make_cudagraph_fx(lambda x: x.sin().cos())(x)
        expected = trace.replay(x)
        ig = trace.indexed_graph
        for node in ig.graph_module.graph.nodes:
            if node.op != "output":
                node_metadata(node).pop("fx_node_id", None)
        plan = SchedulePlan(ig)
        plan.delegate("sin", [ig.fwd.sin])
        scheduled = plan.apply()
        with patch("torch_cudagraph_fx._interpreter.mark_kernels") as annotate:
            got = CudaGraphFxInterpreter(scheduled.graph_module).run(x)
        torch.testing.assert_close(got, (expected,), rtol=0, atol=0)
        assert annotate.call_count > 0
        assert all(
            call.args[0] == {FX_NODE_ANNOTATION_KEY: True}
            for call in annotate.call_args_list
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            with self.assertRaisesRegex(ValueError, "original trace IDs"):
                export_graph(scheduled.graph_module.graph, path)
            assert not path.exists()

    def test_delegate_allows_mixed_phases_but_requires_one_stream(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        nodes = []
        for target in (torch.ops.aten.sin.default, torch.ops.aten.cos.default) * 3:
            value = graph.call_function(target, (value,))
            nodes.append(value)
        graph.output(value)
        ig = _index(graph)
        for node, (phase, stream) in zip(
            nodes,
            [("forward", 0)] * 2 + [("forward", 1)] * 2 + [("backward", 1)] * 2,
        ):
            node_autograd_meta(node)["phase"] = phase
            node_metadata(node)["execution"]["stream"] = stream
        ig = IndexedGraph(ig.graph_module)
        plan = SchedulePlan(ig)
        plan.delegate("invalid", [ig.op_of(nodes[i]) for i in (1, 2)])
        with self.assertRaisesRegex(ValueError, "multiple CUDA streams"):
            plan.apply().graph_module
        plan = SchedulePlan(ig)
        plan.delegate("mixed", [ig.op_of(n) for n in reversed(nodes[2:])])
        plan.delegate("fwd_main", [ig.op_of(n) for n in reversed(nodes[:2])])
        scheduled = plan.apply().graph_module
        self.assertExpectedInline(
            str(list(dict(scheduled.named_children()))),
            "['mixed_0', 'fwd_main_1']",
        )
        self.assertExpectedInline(
            str(list(_regions(scheduled))), "['fwd_main_1', 'mixed_0']"
        )
        assert node_autograd_meta(_regions(scheduled)["mixed_0"]) == {}
        self.assertExpectedInline(
            str(
                [
                    node_autograd_meta(n)["phase"]
                    for n in scheduled.get_submodule("mixed_0").graph.nodes
                    if n.op == "call_function"
                ]
            ),
            "['forward', 'forward', 'backward', 'backward']",
        )
        x = torch.randn(4)
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)

    @requires_gpus(1)
    def test_delegate_forward_and_backward_together(self) -> None:
        trace, x = _trace()
        ig = trace.indexed_graph
        plan = SchedulePlan(ig)
        plan.delegate("step", [ig.fwd, ig.bwd])
        scheduled = plan.apply().graph_module
        expected = trace.replay(x)
        with torch.no_grad():
            got = CudaGraphFxInterpreter(scheduled).run(x)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_delegate_keeps_selected_scalar_outputs_and_projections(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        chunks = graph.call_function(torch.ops.aten.split.Tensor, (value, 2))
        first = graph.call_function(operator.getitem, (chunks, 0))
        element = graph.call_function(operator.getitem, (first, 0))
        sine = graph.call_function(torch.ops.aten.sin.default, (element,))
        size = graph.call_function(torch.ops.aten.sym_size.int, (value, 0))
        cosine = graph.call_function(torch.ops.aten.cos.default, (sine,))
        second = graph.call_function(operator.getitem, (chunks, 1))
        graph.output((cosine, second, size))
        ig = _index(graph)
        for node in (chunks, size):
            del node_metadata(node)["tensor"]
        for node in (first, element, second):
            node_metadata(node)["tensor"] = {"storage_id": 0}
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.fwd])
        scheduled = plan.apply().graph_module
        self.assertExpectedInline(
            str(
                [
                    str(n.target)
                    for n in scheduled.region_0.graph.nodes
                    if n.op == "call_function"
                ]
            ),
            "['aten.split.Tensor', '<built-in function getitem>', '<built-in function getitem>', 'aten.sin.default', 'aten.sym_size.int', 'aten.cos.default', '<built-in function getitem>']",
        )
        x = torch.randn(4)
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)

    def test_storage_accesses_order_nodes_around_a_region(self) -> None:
        sin, zero_, rand_like = (
            torch.ops.aten.sin.default,
            torch.ops.aten.zero_.default,
            torch.ops.aten.rand_like.default,
        )
        # The middle node keeps its place before the call, moves after it, or
        # would have to do both: it writes what the region read before it.
        for first_target, middle_target, outcome in (
            (sin, zero_, "missing from the region"),
            (zero_, sin, "moved"),
            (sin, rand_like, "kept"),
            (rand_like, rand_like, "moved"),
        ):
            for outlined in (False, True):
                with self.subTest(
                    first=first_target, middle=middle_target, outlined=outlined
                ):
                    graph = fx.Graph()
                    value = graph.placeholder("value")
                    first = graph.call_function(first_target, (value,))
                    middle = graph.call_function(middle_target, (value,))
                    last = graph.call_function(torch.ops.aten.cos.default, (value,))
                    graph.output((first, middle, last))
                    ig = _index(graph)
                    plan = SchedulePlan(ig)
                    if outlined:
                        plan.delegate("middle", [ig.op_of(middle)])
                    plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
                    if outcome not in ("moved", "kept"):
                        with self.assertRaisesRegex(ValueError, outcome):
                            plan.apply()
                        continue
                    scheduled = plan.apply().graph_module
                    names = [
                        n.args[0] if n.target is delegate_op else n.name
                        for n in scheduled.graph.nodes
                        if n.op != "get_attr"
                    ]
                    middle_name = "middle_0" if outlined else middle.name
                    region_name = f"region_{int(outlined)}"
                    assert (names.index(middle_name) > names.index(region_name)) == (
                        outcome == "moved"
                    )
                    x = torch.randn(4)
                    torch.manual_seed(0)
                    expected = ig.graph_module(x.clone())
                    torch.manual_seed(0)
                    got = scheduled(x.clone())
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_delegate_moves_consumers_after_the_call_and_keeps_producers(self) -> None:
        graph = fx.Graph()
        value, buffer, source = (
            graph.placeholder(name) for name in ("value", "buffer", "source")
        )
        first = graph.call_function(torch.ops.aten.sin.default, (value,))
        consumer = graph.call_function(torch.ops.aten.cos.default, (first,))
        graph.call_function(torch.ops.aten.copy_.default, (buffer, source))
        scaled = graph.call_function(torch.ops.aten.exp.default, (buffer,))
        last = graph.call_function(torch.ops.aten.mul.Tensor, (first, scaled))
        graph.output((consumer, last))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
        scheduled = plan.apply().graph_module
        # The copy writes the buffer before the region reads it, and exp feeds
        # the region: both stay. cos uses the region's output: it moves.
        self.assertExpectedInline(
            str([n.name for n in scheduled.graph.nodes if n.op == "call_function"]),
            "['copy__default', 'exp_default', 'delegate_op', 'getitem', 'getitem_1', 'cos_default']",
        )
        value, buffer, source = torch.randn(4), torch.randn(4), torch.randn(4)
        torch.testing.assert_close(
            scheduled(value, buffer.clone(), source),
            ig.graph_module(value, buffer.clone(), source),
            rtol=0,
            atol=0,
        )

    def test_delegate_adds_the_views_between_selected_operators(self) -> None:
        aten = torch.ops.aten
        graph = fx.Graph()
        value, weight = graph.placeholder("value"), graph.placeholder("weight")
        graph.call_function(aten.view.default, (weight, [2, 2]), name="before")
        first = graph.call_function(aten.sin.default, (value,), name="first")
        chunks = graph.call_function(aten.split.Tensor, (first, 2), name="chunks")
        half = graph.call_function(operator.getitem, (chunks, 0), name="half")
        row = graph.call_function(aten.unsqueeze.default, (half, 0), name="row")
        graph.call_function(aten.view.default, (value, [2, 2]), name="unrelated")
        square = graph.call_function(aten.view.default, (weight, [2, 2]), name="square")
        column = graph.call_function(aten.select.int, (square, 1, 0), name="column")
        last = graph.call_function(aten.mul.Tensor, (row, column), name="last")
        graph.call_function(aten.view.default, (last, [2]), name="after")
        outside = ("before", "unrelated", "after")
        graph.output(tuple(n for n in graph.nodes if n.name in outside))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
        scheduled = plan.apply().graph_module
        # Views read the region's results (chunks, row) or feed it (square,
        # column); those before, after or beside it stay outside.
        self.assertExpectedInline(
            str([n.name for n in scheduled.graph.nodes if n.op == "call_function"]),
            "['before', 'unrelated', 'delegate_op', 'getitem', 'after']",
        )
        region = scheduled.region_0.graph.nodes
        self.assertExpectedInline(
            str([str(n.target) for n in region if n.op == "call_function"]),
            "['aten.sin.default', 'aten.split.Tensor', '<built-in function getitem>', 'aten.unsqueeze.default', 'aten.view.default', 'aten.select.int', 'aten.mul.Tensor']",
        )
        value, weight = torch.randn(4), torch.randn(4)
        torch.testing.assert_close(
            scheduled(value, weight), ig.graph_module(value, weight), rtol=0, atol=0
        )

    def test_delegate_library_custom_operators(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        scaled = graph.call_function(_scale, (value, 2.0))
        graph.output(graph.call_function(torch.ops.aten.sin.default, (scaled,)))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.fwd])
        scheduled = plan.apply().graph_module
        x = torch.randn(4)
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)

    def test_barriers_are_operators_with_effects_outside_their_schema(self) -> None:
        targets = {
            "aten": torch.ops.aten.sin.default,
            "random": torch.ops.aten.rand_like.default,
            "custom_op": _scale,
            "functional_collective": torch.ops._c10d_functional.all_reduce.default,
            "eager_collective": torch.ops.c10d.allreduce_.default,
            "event": torch.ops.torch_cudagraph_fx.record_event.default,
            "flex_attention": flex_attention,
            "invoke_subgraph": invoke_subgraph,
        }
        graph = fx.Graph()
        value = graph.placeholder("value")
        nodes = {name: graph.call_function(t, (value,)) for name, t in targets.items()}
        self.assertExpectedInline(
            "\n".join(
                f"{name}: delegable={is_delegable(n)} barrier={is_barrier(n)}"
                for name, n in nodes.items()
            ),
            """\
aten: delegable=True barrier=False
random: delegable=True barrier=False
custom_op: delegable=True barrier=False
functional_collective: delegable=False barrier=False
eager_collective: delegable=False barrier=True
event: delegable=False barrier=True
flex_attention: delegable=False barrier=False
invoke_subgraph: delegable=False barrier=True""",
        )

    def test_regions_cross_independent_nodes_but_not_barriers(self) -> None:
        # Cross-stream ordering goes through events, so an independent node on
        # another stream, here an earlier region, keeps its place.
        for stream in (0, 1):
            with self.subTest(stream=stream):
                graph = fx.Graph()
                value = graph.placeholder("value")
                first = graph.call_function(torch.ops.aten.sin.default, (value,))
                middle = graph.call_function(torch.ops.aten.cos.default, (value,))
                last = graph.call_function(torch.ops.aten.sin.default, (first,))
                graph.output((middle, last))
                ig = _index(graph)
                node_metadata(middle)["execution"]["stream"] = stream
                plan = SchedulePlan(ig)
                plan.delegate("middle", [ig.op_of(middle)])
                plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
                scheduled = plan.apply().graph_module
                value = torch.randn(4)
                torch.testing.assert_close(
                    scheduled(value), ig.graph_module(value), rtol=0, atol=0
                )
        graph = fx.Graph()
        value = graph.placeholder("value")
        event = graph.call_function(torch.ops.torch_cudagraph_fx.new_event.default)
        first = graph.call_function(torch.ops.aten.sin.default, (value,))
        graph.call_function(torch.ops.torch_cudagraph_fx.record_event.default, (event,))
        last = graph.call_function(torch.ops.aten.sin.default, (first,))
        graph.output(last)
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
        with self.assertRaisesRegex(ValueError, "crosses the barrier record_event"):
            plan.apply()

    def test_delegate_rejects_unsupported_selected_ops(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        sine = graph.call_function(torch.ops.aten.sin.default, (value,))
        reduced = graph.call_function(
            torch.ops._c10d_functional.all_reduce.default, (sine, "sum", "group")
        )
        graph.output(reduced)
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.fwd])
        with self.assertRaisesRegex(ValueError, "cannot delegate"):
            plan.apply()

    def test_delegate_deduplicates_names_and_rejects_overlapping_selections(
        self,
    ) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        names = ("norm", "norm", "class", "layers[0].norm", "norm")
        nodes = []
        for _ in names:
            value = graph.call_function(torch.ops.aten.sin.default, (value,))
            nodes.append(value)
        graph.output(value)
        ig = _index(graph)
        plan = SchedulePlan(ig)
        for name, node in zip(names, nodes):
            plan.delegate(name, [ig.op_of(node)])
        scheduled = plan.apply().graph_module
        self.assertExpectedInline(
            str(list(_regions(scheduled))),
            "['norm_0', 'norm_1', 'class_2', 'layers[0].norm_3', 'norm_4']",
        )
        x = torch.randn(4)
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)
        for target in ("fwd.sin", "fwd.sin[*]"):
            with self.assertRaisesRegex(TypeError, "handles"):
                plan.delegate("norm", [target])
        plan.delegate("norm", [ig.fwd])
        with self.assertRaises(KeyError):
            plan.apply()

    def test_delegate_requires_producers_before_consumers(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        sine = graph.call_function(torch.ops.aten.sin.default, (value,))
        cosine = graph.call_function(torch.ops.aten.cos.default, (sine,))
        graph.output(cosine)
        ig = _index(graph)
        sine.prepend(cosine)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.fwd])
        with self.assertRaisesRegex(RuntimeError, "used before it has been defined"):
            plan.apply()

    def test_regions_rewrite_a_shared_consumer(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        nodes = [
            graph.call_function(torch.ops.aten.neg.default, (value,)) for _ in range(64)
        ]
        joined = graph.call_function(torch.ops.aten.cat.default, (nodes,))
        tail = graph.call_function(torch.ops.aten.cos.default, (joined,))
        graph.output(tail)
        ig = _index(graph)
        original = str(graph)
        plan = SchedulePlan(ig)
        plan.delegate("wide", [ig.op_of(n) for n in nodes])
        plan.delegate("tail", [ig.op_of(tail)])
        scheduled = plan.apply().graph_module
        value = torch.randn(4)
        torch.testing.assert_close(
            scheduled(value), ig.graph_module(value), rtol=0, atol=0
        )
        assert str(graph) == original

    def test_trace_ids_are_optional_provenance_without_changing_trace(
        self,
    ) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        first = graph.call_function(torch.ops.aten.sin.default, (value,))
        second = graph.call_function(torch.ops.aten.cos.default, (first,))
        backward = graph.call_function(torch.ops.aten.neg.default, (second,))
        graph.output((first, backward))
        ig = _index(graph)
        node_autograd_meta(backward).update(
            phase="backward", forward_node_ids=[node_fx_id(first), node_fx_id(second)]
        )
        original = deepcopy([node_metadata(n) for n in graph.nodes])
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.op_of(first), ig.op_of(second)])
        scheduled = plan.apply().graph_module
        nodes = [n for n in scheduled.graph.nodes if n.op != "output"]
        call = _regions(scheduled)["region_0"]
        assert "fx_node_id" not in node_metadata(call)
        assert all("fx_node_id" not in node_metadata(n) for n in call.users)
        remaining = next(n for n in nodes if n.target is torch.ops.aten.neg.default)
        assert node_autograd_meta(remaining)["forward_node_ids"] == [1, 2]
        assert node_fx_id(remaining) == node_fx_id(backward)
        assert [node_metadata(n) for n in graph.nodes] == original
        x = torch.randn(4)
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)

        for node in graph.nodes:
            node_metadata(node).pop("fx_node_id", None)
        scheduled = plan.apply().graph_module
        torch.testing.assert_close(scheduled(x), ig.graph_module(x), rtol=0, atol=0)

    def test_later_delegates_resolve_updated_index_and_preserve_source(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        first = graph.call_function(torch.ops.aten.sin.default, (value,))
        second = graph.call_function(torch.ops.aten.sin.default, (first,))
        last = graph.call_function(torch.ops.aten.cos.default, (second,))
        graph.output(last)
        ig = _index(graph)
        original = str(graph)
        plan = SchedulePlan(ig)
        plan.delegate("pair", [ig.fwd.sin])
        with self.assertRaises(AttributeError):
            plan.delegate("inner", [ig.delegate.pair_0.sin[0]])
        outlined = plan.apply()
        plan = SchedulePlan(outlined)
        plan.delegate("inner", [outlined.delegate.pair_0.sin[0]])
        plan.delegate("tail", [outlined.fwd.cos])
        scheduled = plan.apply()
        self.assertExpectedInline(
            "\n".join(op.path for op in scheduled),
            """\
delegate.pair_0.sin[1]
delegate.inner_1.sin
delegate.tail_2.cos""",
        )
        assert "inner_1" in _regions(scheduled.graph_module.pair_0)
        second_plan = SchedulePlan(scheduled)
        second_plan.delegate("inner", [scheduled.delegate.pair_0.sin[1]])
        again = second_plan.apply()
        assert "inner_3" in _regions(again.graph_module.pair_0)
        assert scheduled.delegate.pair_0.sin[1].path == "delegate.pair_0.sin[1]"
        assert str(graph) == original
        x = torch.randn(4)
        for result in (scheduled, again):
            torch.testing.assert_close(
                result.graph_module(x), ig.graph_module(x), rtol=0, atol=0
            )

    def test_dependent_regions_preserve_intervening_mutation(self) -> None:
        graph = fx.Graph()
        value, other = graph.placeholder("value"), graph.placeholder("other")
        first = graph.call_function(torch.ops.aten.sin.default, (other,))
        consumer = graph.call_function(torch.ops.aten.cos.default, (other,))
        graph.call_function(torch.ops.aten.add_.Tensor, (value, 1))
        late = graph.call_function(torch.ops.aten.sin.default, (value,))
        last = graph.call_function(torch.ops.aten.add.Tensor, (first, late))
        result = graph.call_function(torch.ops.aten.add.Tensor, (consumer, first))
        graph.output((last, result, value))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("consumer", [ig.op_of(consumer), ig.op_of(result)])
        plan.delegate("producer", [ig.op_of(first), ig.op_of(last)])
        scheduled = plan.apply().graph_module
        self.assertExpectedInline(
            str(list(dict(scheduled.named_children()))), "['consumer_0', 'producer_1']"
        )
        self.assertExpectedInline(
            str(list(_regions(scheduled))), "['producer_1', 'consumer_0']"
        )
        value, other = torch.randn(4), torch.randn(4)
        torch.testing.assert_close(
            scheduled(value.clone(), other),
            ig.graph_module(value.clone(), other),
            rtol=0,
            atol=0,
        )

    def test_regions_cannot_form_a_dependency_cycle(self) -> None:
        graph = fx.Graph()
        value = graph.placeholder("value")
        first = graph.call_function(torch.ops.aten.sin.default, (value,))
        second = graph.call_function(torch.ops.aten.cos.default, (value,))
        third = graph.call_function(torch.ops.aten.sin.default, (second,))
        fourth = graph.call_function(torch.ops.aten.cos.default, (first,))
        graph.output((third, fourth))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("first", [ig.op_of(first), ig.op_of(third)])
        plan.delegate("second", [ig.op_of(second), ig.op_of(fourth)])
        with self.assertRaisesRegex(
            ValueError,
            re.escape(
                "delegate.first_0 is missing from the region but cannot be delegated; split "
                "the region (fwd.cos[0] -> delegate.first_0 -> fwd.cos[1])"
            ),
        ):
            plan.apply().graph_module

    def test_region_writes_exclude_accesses_outside_its_interval(self) -> None:
        graph = fx.Graph()
        value, other = graph.placeholder("value"), graph.placeholder("other")
        graph.call_function(torch.ops.aten.zero_.default, (value,))
        first = graph.call_function(torch.ops.aten.add_.Tensor, (value, 1))
        middle = graph.call_function(torch.ops.aten.cos.default, (other,))
        last = graph.call_function(torch.ops.aten.sin.default, (value,))
        graph.call_function(torch.ops.aten.add_.Tensor, (value, 1))
        graph.output((last, middle, value))
        ig = _index(graph)
        plan = SchedulePlan(ig)
        plan.delegate("region", [ig.op_of(first), ig.op_of(last)])
        scheduled = plan.apply().graph_module
        value, other = torch.randn(4), torch.randn(4)
        torch.testing.assert_close(
            scheduled(value.clone(), other),
            ig.graph_module(value.clone(), other),
            rtol=0,
            atol=0,
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import operator
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable, TypeAlias

import torch
import torch.fx as fx
from torch.utils._pytree import tree_leaves
from torch_cudagraph_fx._indexed_graph import IndexedGraph, Op, OpGroup, Scope
from torch_cudagraph_fx._interpreter import fused_op
from torch_cudagraph_fx._metadata import (
    CUDAGRAPH_FX_METADATA_KEY,
    FX_NODE_ID_KEY,
    node_metadata,
    node_stream,
    node_tensor_meta,
)

logger: logging.Logger = logging.getLogger(__name__)

Selection: TypeAlias = Scope | OpGroup | Op
Storage: TypeAlias = int | str | None

# Random operators read and advance the generator state, which no argument
# carries; it is one more storage, so they keep their order among themselves.
RNG_STATE = "rng_state"
_COMMUNICATION = {"c10d", "_c10d_functional", "_c10d_functional_autograd"}
_FUNCTIONAL_HIGHER_ORDER_OPS = {"flex_attention", "flex_attention_backward"}


@runtime_checkable
class PythonOpOverload(Protocol):
    _custom_op: Any
    _custom_op_overload_name: str


def is_barrier(node: fx.Node) -> bool:
    """An operator whose effect is not visible in its inputs, outputs and schema.

    Events order all earlier or later work on their stream. Eager collectives
    write their tensors asynchronously, without schema write annotations, and
    complete at a ``Work.wait`` that is not in the graph. Higher-order operators
    have no schema, so only known functional ones are ordered by their edges.
    """
    target = node.target
    if node.op == "call_module":
        return True
    if node.op != "call_function" or target in (operator.getitem, fused_op):
        return False
    if isinstance(target, torch._ops.HigherOrderOperator):
        return target.name() not in _FUNCTIONAL_HIGHER_ORDER_OPS
    if not isinstance(target, torch.library.OpOverload):
        return True
    return target.namespace == "c10d" or target in {
        torch.ops.torch_cudagraph_fx.new_event.default,
        torch.ops.torch_cudagraph_fx.record_event.default,
        torch.ops.torch_cudagraph_fx.wait_event.default,
    }


def is_fusable(node: fx.Node) -> bool:
    """Any operator with a schema, except collectives and barriers."""
    target = node.target
    return (
        isinstance(target, torch.library.OpOverload)
        and target.namespace not in _COMMUNICATION
        and not is_barrier(node)
    )


def _is_view(node: fx.Node) -> bool:
    """An operator whose results alias its inputs, which it does not write."""
    target = node.target
    return isinstance(target, torch.library.OpOverload) and target.is_view


def _views_inside(nodes: set[fx.Node]) -> list[fx.Node]:
    """The views between the first and last of ``nodes`` that read their results,
    and the views after the first that feed them."""
    region = set(nodes)
    first, last = min(region), max(region)
    views: list[fx.Node] = []
    for node in _span(first, last):
        if node in region or not (_is_view(node) or node.target is operator.getitem):
            continue
        if any(i in region for i in node.all_input_nodes):
            region.add(node)
            if node.target is not operator.getitem:
                views.append(node)
    pending = list(region)
    while pending:
        for i in pending.pop().all_input_nodes:
            if i not in region and i > first and _is_view(i):
                region.add(i)
                views.append(i)
                pending.append(i)
    return views


@dataclass(frozen=True, eq=False)
class OutlineRegion:
    name: str
    paths: tuple[str, ...]
    _operation_index: int = field(default=-1, repr=False)

    def apply(self, indexed_graph: IndexedGraph) -> tuple[fx.Node, tuple[Op, ...]]:  # noqa: C901
        selected = {
            op.node for path in self.paths for op in indexed_graph.resolve(path)
        }
        if not selected:
            raise ValueError(f"region {self.name} is empty")
        if unfusable := [n for n in selected if not is_fusable(n)]:
            raise ValueError(f"region {self.name} cannot fuse {unfusable[:3]}")
        if len({n.graph for n in selected}) != 1:
            raise ValueError(f"region {self.name} selects nodes from different graphs")
        selected.update(_views_inside(selected))
        pending = list(selected)
        while pending:
            node = pending.pop()
            for user in node.users:
                if user.target is operator.getitem and user not in selected:
                    selected.add(user)
                    pending.append(user)
        nodes = [n for n in _span(min(selected), max(selected)) if n in selected]
        gm = nodes[0].graph.owning_module
        if self.name in indexed_graph.fuse or hasattr(gm, self.name):
            raise ValueError(f"region {self.name!r} is already a graph attribute")
        moved = _check_region(nodes, self.name, indexed_graph)
        anchor = nodes[-1]
        for node in moved:
            anchor.append(node)
            anchor = node
        if moved:
            logger.info(
                "region %s: moved %d dependent nodes after its call: %s",
                self.name,
                len(moved),
                ", ".join(n.name for n in moved),
            )
        members = set(nodes)
        inputs, outputs = _boundary(nodes)
        users = {u for n in outputs for u in n.users if u not in members}
        constants, copied = _outline(gm, nodes, self.name)
        with gm.graph.inserting_after(nodes[-1]):
            region = gm.graph.get_attr(self.name)
        with gm.graph.inserting_after(region):
            call = gm.graph.call_function(
                fused_op, (self.name, region, *inputs, *constants)
            )
        region.meta[CUDAGRAPH_FX_METADATA_KEY] = {}
        call.meta[CUDAGRAPH_FX_METADATA_KEY] = {
            "execution": {"stream": node_stream(nodes[0])},
            "fusion_region": self.name,
            "storage_reads": list(set().union(*(_reads(n) for n in nodes))),
            "storage_writes": list(set().union(*(_writes(n) for n in nodes))),
        }
        replacements = {}
        previous = call
        for i, node in enumerate(outputs):
            with gm.graph.inserting_after(previous):
                previous = gm.graph.call_function(operator.getitem, (call, i))
            previous.meta = deepcopy(node.meta)
            node_metadata(previous).pop(FX_NODE_ID_KEY, None)
            replacements[node] = previous
        for user in users:
            user.args, user.kwargs = fx.node.map_arg(
                (user.args, user.kwargs), lambda n: replacements.get(n, n)
            )
        for node in reversed(nodes):
            gm.graph.erase_node(node)

        removed = tuple(op for n in nodes if (op := indexed_graph.op_of(n)) is not None)
        indexed_graph.replace_region(nodes, call, copied)
        return call, removed


PlacementTarget: TypeAlias = Selection | OutlineRegion
_Target: TypeAlias = str | OutlineRegion


@dataclass(frozen=True)
class _Move:
    target: _Target
    anchor: _Target
    before: bool


@dataclass(frozen=True, eq=False)
class StreamBranch:
    """A side-stream block recorded by a schedule plan."""

    targets: tuple[_Target, ...] = field(repr=False)
    stream: str
    _operation_index: int = field(repr=False)


@dataclass(frozen=True)
class _Join:
    branch: StreamBranch
    before: _Target | None


class SchedulePlan:
    def __init__(self, indexed_graph: IndexedGraph) -> None:
        self.indexed_graph = indexed_graph
        self._operations: list[_Move | StreamBranch | _Join | OutlineRegion] = []
        self._next_region = len(indexed_graph.fuse)

    def _targets(self, target: PlacementTarget) -> list[_Target]:
        if isinstance(target, OutlineRegion):
            index = target._operation_index
            if not (
                0 <= index < len(self._operations) and self._operations[index] is target
            ):
                raise ValueError(
                    f"fusion {target.name!r} was not recorded by this plan"
                )
            return [target]
        return [op.path for op in self.indexed_graph.resolve(target)]

    def _single_target(self, target: PlacementTarget) -> _Target:
        ops = self._targets(target)
        if len(ops) != 1:
            raise ValueError("expected a single operator or fused call")
        return ops[0]

    def move(
        self,
        target: PlacementTarget,
        *,
        before: PlacementTarget | None = None,
        after: PlacementTarget | None = None,
    ) -> None:
        """Place one operator or fusion immediately before or after an anchor on its stream."""
        if (before is None) == (after is None):
            raise ValueError("move requires exactly one of before or after")
        anchor = before if before is not None else after
        assert anchor is not None
        self._operations.append(
            _Move(
                self._single_target(target),
                self._single_target(anchor),
                before is not None,
            )
        )

    def assign_stream(
        self, target: PlacementTarget | Sequence[PlacementTarget], *, stream: str
    ) -> StreamBranch:
        """Fork a contiguous block onto a named side stream at its scheduled position."""
        if not isinstance(stream, str) or not stream:
            raise ValueError("stream must be a nonempty name")
        targets = (
            [target]
            if isinstance(target, (Op, OpGroup, Scope, OutlineRegion))
            else target
        )
        if isinstance(targets, str):
            raise TypeError("assign_stream expects operator handles")
        selected = tuple(op for selection in targets for op in self._targets(selection))
        if not selected:
            raise ValueError("assign_stream selects nothing")
        branch = StreamBranch(selected, stream, len(self._operations))
        self._operations.append(branch)
        return branch

    def join(
        self, branch: StreamBranch, *, before: PlacementTarget | None = None
    ) -> None:
        """Wait for the branch on its original stream before an operator, or at graph exit."""
        if not isinstance(branch, StreamBranch):
            raise TypeError("join expects the handle returned by assign_stream")
        index = branch._operation_index
        if not (
            0 <= index < len(self._operations) and self._operations[index] is branch
        ):
            raise ValueError("stream branch was not recorded by this plan")
        self._operations.append(
            _Join(branch, None if before is None else self._single_target(before))
        )

    def fuse(self, name: str, targets: Sequence[Selection]) -> OutlineRegion:
        """Fuse the selected operators and return the fused call's scheduling handle.

        The views between the operators that read their results or feed them join
        the region when the plan is applied.
        """
        if isinstance(targets, (str, Scope, OpGroup, Op)):
            raise TypeError("targets must be a sequence of selections")
        if not targets:
            raise ValueError(f"region {name} selects nothing")
        ops = []
        for target in targets:
            if not isinstance(target, (Scope, OpGroup, Op)):
                raise TypeError("fusion targets must be Op, OpGroup or Scope handles")
            ops.extend(self.indexed_graph.resolve(target))
        region = OutlineRegion(
            f"{name}_{self._next_region}",
            tuple(op.path for op in ops),
            len(self._operations),
        )
        self._operations.append(region)
        self._next_region += 1
        return region

    def apply(self) -> IndexedGraph:
        for module in self.indexed_graph.graph_module.modules():
            if isinstance(module, fx.GraphModule):
                module.graph.lint()
        indexed_graph = self.indexed_graph.copy()
        calls: dict[OutlineRegion, fx.Node] = {}
        owners: dict[str, OutlineRegion] = {}
        branches: dict[fx.Node, StreamBranch] = {}
        joins: dict[StreamBranch, _Target | None] = {}

        def resolve(target: _Target) -> fx.Node:
            if isinstance(target, OutlineRegion):
                return calls[target]
            if target in owners:
                raise ValueError(
                    f"{target} is inside {owners[target].name}; move the fused call as a unit"
                )
            return indexed_graph.resolve(target)[0].node

        for op in self._operations:
            if isinstance(op, OutlineRegion):
                call, removed = op.apply(indexed_graph)
                calls[op] = call
                owners.update((member.path, op) for member in removed)
                if branches:
                    _inherit_branch(call, removed, branches)
            elif isinstance(op, _Move):
                _move(
                    indexed_graph,
                    resolve(op.target),
                    resolve(op.anchor),
                    op.before,
                    branches,
                )
            elif isinstance(op, _Join):
                if op.branch in joins:
                    raise ValueError(
                        f"branch on {op.branch.stream!r} is joined more than once"
                    )
                joins[op.branch] = op.before
            else:
                for target in op.targets:
                    if isinstance(target, str) and target in owners:
                        region = owners[target]
                        if region not in op.targets and any(
                            path not in op.targets
                            and not _is_view(self.indexed_graph.resolve(path)[0].node)
                            for path in region.paths
                        ):
                            raise ValueError(
                                f"assign {region.name} as a unit using its fusion handle or all of its compute operators"
                            )
                        target = region
                    node = resolve(target)
                    _check_placement(indexed_graph, node)
                    if branches.setdefault(node, op) is not op:
                        raise ValueError(
                            f"{_path(node, indexed_graph)} already belongs to another branch"
                        )
        if branches:
            graph = indexed_graph.graph_module.graph
            output = next(n for n in reversed(graph.nodes) if n.op == "output")
            anchors = {}
            for branch, target in joins.items():
                if isinstance(target, str):
                    target = owners.get(target, target)
                anchors[branch] = output if target is None else resolve(target)
            _place_streams(indexed_graph, branches, anchors)
        for module in indexed_graph.graph_module.modules():
            if isinstance(module, fx.GraphModule):
                module.graph.lint()
                module.recompile()
        return indexed_graph


def _span(first: fx.Node, last: fx.Node) -> Iterator[fx.Node]:
    node = first
    for _ in range(len(first.graph.nodes)):
        yield node
        if node is last:
            return
        node = node.next
    raise ValueError("region end is not reachable in graph order")


def _placement_barrier(node: fx.Node) -> bool:
    return (
        is_barrier(node)
        or (
            isinstance(node.target, torch.library.OpOverload)
            and node.target.namespace in _COMMUNICATION
        )
        or None in _writes(node)
    )


def _paired_launch(node: fx.Node) -> fx.Node | None:
    """Return the launch if this node is either endpoint of an explicit collective wait."""
    if (
        not isinstance(node.target, torch.library.OpOverload)
        or node.target.namespace not in _COMMUNICATION
    ):
        return None
    for wait in node.graph.nodes:
        if (
            not isinstance(wait.target, torch.library.OpOverload)
            or wait.target.name() != "_c10d_functional::wait_tensor"
            or len(wait.all_input_nodes) != 1
        ):
            continue
        (wait_input,) = wait.all_input_nodes
        launch = wait_input
        while _is_view(launch) and len(launch.all_input_nodes) == 1:
            (launch,) = launch.all_input_nodes
        if not isinstance(launch.target, torch.library.OpOverload):
            continue
        if (
            node in (wait, launch)
            and launch.target.name()
            in {
                "_c10d_functional::all_gather_into_tensor",
                "_c10d_functional::all_reduce",
                "_c10d_functional::reduce_scatter_tensor",
            }
            and node_stream(launch) == node_stream(wait)
            and _storages(launch.all_input_nodes)
            and _storages([launch]) & _storages([wait_input])
        ):
            return launch
    return None


def _uses_launch(node: fx.Node, launch: fx.Node) -> bool:
    """A wrapper around an async tensor may have a distinct traced storage."""
    pending = list(node.all_input_nodes)
    seen = set()
    while pending:
        value = pending.pop()
        if value is launch:
            return True
        if value > launch and value not in seen:
            seen.add(value)
            pending.extend(value.all_input_nodes)
    return False


def _check_placement(ig: IndexedGraph, node: fx.Node) -> None:
    if node.graph is not ig.graph_module.graph:
        raise ValueError(f"cannot place {_path(node, ig)} outside its graph")
    if _placement_barrier(node):
        raise ValueError(f"cannot place {_path(node, ig)}: {_barrier_reason(node)}")


def _barrier_reason(node: fx.Node) -> str:
    if node.target is torch.ops.torch_cudagraph_fx.new_event.default:
        return "event creation is kept with its record/wait sequence"
    if node.target in (
        torch.ops.torch_cudagraph_fx.record_event.default,
        torch.ops.torch_cudagraph_fx.wait_event.default,
    ):
        return "the event orders work on its stream"
    if (
        isinstance(node.target, torch.library.OpOverload)
        and node.target.namespace in _COMMUNICATION
    ):
        return "collective launch and wait order must be preserved"
    return "its effects cannot be reordered safely"


def _inherit_branch(
    call: fx.Node, removed: tuple[Op, ...], branches: dict[fx.Node, StreamBranch]
) -> None:
    placements = (
        branches.pop(op.node, None)
        for op in removed
        if op.node in branches or not _is_view(op.node)
    )
    branch = next(placements, None)
    if any(other is not branch for other in placements):
        raise ValueError(f"region {call.args[0]} has conflicting stream assignments")
    if branch is not None:
        branches[call] = branch


def _projection_parent(node: fx.Node) -> fx.Node | None:
    if node.target is operator.getitem:
        parent = node.args[0]
        if isinstance(parent, fx.Node) and not node_tensor_meta(parent):
            return parent
    return None


def _logical_stream(
    node: fx.Node, branches: dict[fx.Node, StreamBranch]
) -> tuple[int, str | None]:
    branch = branches.get(node)
    if (parent := _projection_parent(node)) is not None and parent in branches:
        node = parent
        branch = branches[parent]
    return node_stream(node) or 0, branch.stream if branch is not None else None


def _move_unit(node: fx.Node) -> list[fx.Node]:
    if node.target is not fused_op:
        return [node]
    # The submodule lookup and tuple projections travel with the kernel call.
    module = node.args[1]
    assert isinstance(module, fx.Node) and module.op == "get_attr"
    return [
        module,
        node,
        *sorted(u for u in node.users if u.target is operator.getitem),
    ]


def _crossing_reason(
    crossed: fx.Node,
    members: list[fx.Node],
    stream: tuple[int, str | None],
    later: bool,
    branches: dict[fx.Node, StreamBranch],
) -> str | None:
    if _placement_barrier(crossed):
        return _barrier_reason(crossed)
    if crossed.op == "call_function" and _logical_stream(crossed, branches) != stream:
        return "the operators are on different streams"
    for member in members:
        producer, consumer = (member, crossed) if later else (crossed, member)
        if _depends(consumer, producer):
            if producer in consumer.all_input_nodes:
                return "the consumer needs its producer's output"
            if RNG_STATE in _writes(producer) and RNG_STATE in _writes(consumer):
                return "both operators advance the same RNG state"
            return "the operators access the same storage and one writes it"
    return None


def _move(
    ig: IndexedGraph,
    node: fx.Node,
    anchor: fx.Node,
    before: bool,
    branches: dict[fx.Node, StreamBranch],
) -> None:
    launch = _paired_launch(node)
    if launch is None:
        _check_placement(ig, node)
    stream = _logical_stream(node, branches)
    if (
        node.graph is not ig.graph_module.graph
        or anchor.graph is not node.graph
        or stream != _logical_stream(anchor, branches)
    ):
        raise ValueError("move needs a target and anchor on the same stream and graph")
    if node is anchor:
        raise ValueError("move target and anchor must differ")
    members = _move_unit(node)
    anchors = _move_unit(anchor)
    at = anchors[0] if before else anchors[-1]
    later = node < at
    first, last = (node, at) if later else (at, node)
    live_inputs = _reads(launch) | _storages([launch]) if launch is not None else set()
    for crossed in _span(first, last):
        if crossed in members or (crossed is at and before == later):
            continue
        if live_inputs & _writes(crossed):
            reason = "the collective input must stay unchanged until its wait"
        elif (
            later
            and launch is not None
            and launch is not node
            and _uses_launch(crossed, launch)
        ):
            reason = "this consumer needs the completed collective"
        else:
            reason = _crossing_reason(crossed, members, stream, later, branches)
        if reason is not None:
            raise ValueError(
                f"cannot move {_path(node, ig)} across {_path(crossed, ig)}: {reason}"
            )
    if before:
        insert = at.prepend
    else:
        insert = at.append
        members.reverse()
    for member in members:
        insert(member)


def _event_before(anchor: fx.Node, target: Any, stream: int, *args: fx.Node) -> fx.Node:
    with anchor.graph.inserting_before(anchor):
        node = anchor.graph.call_function(target, args)
    node.meta[CUDAGRAPH_FX_METADATA_KEY] = {"execution": {"stream": stream}}
    return node


def _wait_with_inputs(event: Any, *live_inputs: Any) -> None:
    """Keep the fork's inputs alive until the allocating stream has enqueued its wait."""
    torch.ops.torch_cudagraph_fx.wait_event.default(event)


def _record_event_before(anchor: fx.Node, stream: int) -> fx.Node:
    ops = torch.ops.torch_cudagraph_fx
    event = _event_before(anchor, ops.new_event.default, stream)
    _event_before(anchor, ops.record_event.default, stream, event)
    return event


def _branch_blocks(
    nodes: list[fx.Node], branches: dict[fx.Node, StreamBranch]
) -> dict[StreamBranch, list[fx.Node]]:
    blocks: dict[StreamBranch, list[fx.Node]] = {}
    previous = None
    for node in nodes:
        if node.op in ("get_attr", "placeholder"):
            continue
        branch = branches.get(node)
        parent = _projection_parent(node)
        if (
            previous is not None
            and parent is not None
            and branches.get(parent) is previous
        ):
            branch = branches[node] = previous
        if branch is not None:
            if branch in blocks and previous is not branch:
                raise ValueError(
                    f"branch on {branch.stream!r} must be contiguous in the final graph"
                )
            blocks.setdefault(branch, []).append(node)
        previous = branch
    return blocks


def _check_branch_window(
    ig: IndexedGraph,
    branch: StreamBranch,
    block: list[fx.Node],
    anchor: fx.Node,
    branches: dict[fx.Node, StreamBranch],
) -> None:
    source = node_stream(block[0]) or 0
    if any((node_stream(n) or 0) != source for n in block):
        raise ValueError(f"branch on {branch.stream!r} spans multiple original streams")
    if (
        anchor.graph is not block[0].graph
        or anchor in branches
        or (anchor.op != "output" and (node_stream(anchor) or 0) != source)
    ):
        raise ValueError(
            f"join for {branch.stream!r} needs an anchor on the original stream"
        )
    if anchor <= block[-1]:
        raise ValueError(f"join for {branch.stream!r} must follow the entire block")
    results = set(block)
    writes = set().union(*(_writes(n) for n in block))
    accesses = writes | _storages(block) | set().union(*(_reads(n) for n in block))
    for node in _span(block[-1].next, anchor):
        if node is anchor:
            break
        if (parent := _projection_parent(node)) is not None and parent in results:
            # A tuple projection forwards the branch value without launching GPU work.
            results.add(node)
            accesses.update(_storages([node]))
            continue
        if _placement_barrier(node):
            reason = _barrier_reason(node)
        elif not results.isdisjoint(node.all_input_nodes):
            reason = "it consumes a branch result"
        elif not writes.isdisjoint(_reads(node)) or not accesses.isdisjoint(
            _writes(node)
        ):
            reason = "it conflicts with storage accessed by the branch"
        else:
            continue
        raise ValueError(
            f"join for {branch.stream!r} must be before {_path(node, ig)}: {reason}"
        )


def _place_streams(
    ig: IndexedGraph,
    branches: dict[fx.Node, StreamBranch],
    anchors: dict[StreamBranch, fx.Node],
) -> None:
    nodes = list(ig.graph_module.graph.nodes)
    blocks = _branch_blocks(nodes, branches)
    for branch, block in blocks.items():
        if branch not in anchors:
            raise ValueError(
                f"branch on {branch.stream!r} needs an explicit join before graph exit"
            )
        _check_branch_window(ig, branch, block, anchors[branch], branches)

    names: dict[str, int] = {}
    next_stream = 1 + max(
        (node_stream(n) or 0 for n in nodes if n.op == "call_function"), default=0
    )
    completions = {}
    for branch, block in blocks.items():
        source = node_stream(block[0]) or 0
        dest = names.setdefault(branch.stream, next_stream + len(names))
        inputs, outputs = _boundary(block)
        ready = _record_event_before(block[0], source)
        _event_before(
            block[0], torch.ops.torch_cudagraph_fx.wait_event.default, dest, ready
        )
        done = _record_event_before(block[-1].next, dest)
        completions[branch] = source, done, inputs
        for node in block:
            execution = node_metadata(node).setdefault("execution", {})
            assert isinstance(execution, dict)
            execution["stream"] = dest
        for node in outputs:
            node_metadata(node)["original_stream"] = source

    for branch, anchor in anchors.items():
        source, done, inputs = completions[branch]
        wait = (
            _wait_with_inputs
            if inputs
            else torch.ops.torch_cudagraph_fx.wait_event.default
        )
        _event_before(anchor, wait, source, done, *inputs)


def _boundary(nodes: list[fx.Node]) -> tuple[list[fx.Node], list[fx.Node]]:
    members = set(nodes)
    inputs = list(
        dict.fromkeys(i for n in nodes for i in n.all_input_nodes if i not in members)
    )
    outputs = [n for n in nodes if any(u not in members for u in n.users)]
    return inputs, outputs


def _is_random(node: fx.Node) -> bool:
    target = node.target
    return (
        isinstance(target, torch.library.OpOverload)
        and torch.Tag.nondeterministic_seeded in target.tags
    )


def _writes(node: fx.Node) -> set[Storage]:
    """Torch exposes argument alias information only through OpOverload._schema."""
    if node.target is fused_op:
        return set(node_metadata(node)["storage_writes"])
    if not isinstance(node.target, torch.library.OpOverload):
        return set()
    writes: set[Storage] = {RNG_STATE} if _is_random(node) else set()
    for i, arg in enumerate(node.target._schema.arguments):
        if arg.alias_info is None or not arg.alias_info.is_write:
            continue
        value = node.args[i] if i < len(node.args) else node.kwargs.get(arg.name)
        for leaf in tree_leaves(value):
            if leaf is None:
                continue
            storage = (
                node_tensor_meta(leaf).get("storage_id")
                if isinstance(leaf, fx.Node)
                else None
            )
            writes.add(storage if isinstance(storage, int) else None)
    return writes


def _storages(nodes: Sequence[fx.Node]) -> set[int]:
    return {
        sid
        for n in nodes
        if isinstance(sid := node_tensor_meta(n).get("storage_id"), int)
    }


def _reads(node: fx.Node) -> set[Storage]:
    if node.target is fused_op:
        return set(node_metadata(node)["storage_reads"])
    reads: set[Storage] = set(_storages(node.all_input_nodes))
    if _is_random(node):
        reads.add(RNG_STATE)
    return reads


def _path(node: fx.Node, indexed_graph: IndexedGraph) -> str:
    while node.target is operator.getitem:
        node = node.args[0]
    if node.target is fused_op:
        return f"fuse.{node.args[0]}"
    op = indexed_graph.op_of(node)
    return node.name if op is None else op.path


def _depends(node: fx.Node, other: fx.Node) -> bool:
    """Whether ``node`` must run after ``other``: it reads a value of ``other``, or
    the two access one storage and one of them writes it."""
    writes = _writes(other)
    return (
        other in node.all_input_nodes
        or bool(_reads(node) & writes)
        or bool(_writes(node) & (_reads(other) | writes | _storages([other])))
    )


def _missing_error(
    name: str,
    member: fx.Node,
    nodes: list[fx.Node],
    moved: list[fx.Node],
    indexed_graph: IndexedGraph,
) -> ValueError:
    """The region operator ``member`` depends on moved nodes, which depend on the
    region; name them and the path from a region operator through them."""
    path = [next(m for m in moved if _depends(member, m)), member]
    while path[0] not in nodes:
        earlier = [n for n in (*nodes, *moved) if n < path[0]]
        previous = next((n for n in earlier if _depends(path[0], n)), None)
        if previous is None:
            break
        path.insert(0, previous)
    missing = [n for n in path if n not in nodes]
    names = list(dict.fromkeys(_path(n, indexed_graph) for n in missing))
    chain = " -> ".join(dict.fromkeys(_path(n, indexed_graph) for n in path))
    verb, it = ("is", "it") if len(names) == 1 else ("are", "them")
    problem = f"region {name}: {', '.join(names)} {verb} missing from the region"
    if all(is_fusable(n) for n in missing if n.target is not operator.getitem):
        return ValueError(f"{problem}; add {it} to form a valid region ({chain})")
    return ValueError(f"{problem} but cannot be fused; split the region ({chain})")


def _check_region(
    nodes: list[fx.Node], name: str, indexed_graph: IndexedGraph
) -> list[fx.Node]:
    """Return the nodes between the region's operators that depend on it, in
    graph order; they move after its call, which runs at its last operator.

    A node depends on the region through a data edge, or through a storage the
    region accessed before it, with one of the two accesses writing. Every other
    node keeps its place before the call. A region operator that depends on a
    moved node would have to run both before and after it.
    """
    members = set(nodes)
    _, outputs = _boundary(nodes)
    writes = set().union(*(_writes(n) for n in nodes))
    if not outputs and not writes:
        raise ValueError(f"region {name} has no outputs or writes")
    streams = {node_stream(n) for n in nodes if n.target is not operator.getitem}
    if len(streams) != 1:
        raise ValueError(f"region {name} spans multiple CUDA streams")
    if None in writes:
        raise ValueError(f"region {name} writes storage of unknown identity")
    read: set[Storage] = set()
    written: set[Storage] = set()
    moved: dict[fx.Node, None] = {}
    moved_read: set[Storage] = set()
    moved_written: set[Storage] = set()
    for node in _span(nodes[0], nodes[-1]):
        if node not in members and is_barrier(node):
            raise ValueError(f"region {name} crosses the barrier {node}")
        node_reads, node_writes = _reads(node), _writes(node)
        if node in members:
            if (
                any(i in moved for i in node.all_input_nodes)
                or node_reads & moved_written
                or node_writes & (moved_read | moved_written)
            ):
                raise _missing_error(name, node, nodes, list(moved), indexed_graph)
            read |= node_reads | _storages([node])
            written |= node_writes
            continue
        if None in node_writes:
            raise ValueError(
                f"region {name}: {node} writes storage of unknown identity"
            )
        if (
            any(i in members or i in moved for i in node.all_input_nodes)
            or node_reads & written
            or node_writes & (read | written)
        ):
            moved[node] = None
            moved_read |= node_reads
            moved_written |= node_writes
            read |= node_reads
            written |= node_writes
    return list(moved)


_CONSTANT_TYPES = (
    bool,
    int,
    float,
    str,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)


def constant_type(node: fx.Node) -> str | None:
    if node.op != "placeholder":
        return None
    constant = node.meta.get(CUDAGRAPH_FX_METADATA_KEY, {}).get("constant")
    return constant if isinstance(constant, str) else None


def _outline(
    gm: fx.GraphModule, nodes: list[fx.Node], name: str
) -> tuple[list[Any], list[fx.Node]]:
    """Lift literal arguments into inputs so regions differing only in constants
    share generated code and each call supplies its own values."""
    inputs, outputs = _boundary(nodes)
    sub = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for i, node in enumerate(inputs):
        env[node] = sub.placeholder(f"arg_{i}")
        env[node].meta = deepcopy(node.meta)
    constants: list[Any] = []
    first_op: fx.Node | None = None

    def lift(value: Any) -> Any:
        # Exact types only: subclasses such as enums keep their identity.
        if type(value) not in _CONSTANT_TYPES:
            return value
        with sub.inserting_before(first_op):
            placeholder = sub.placeholder(
                f"const_{len(constants)}", type_expr=type(value)
            )
        placeholder.meta[CUDAGRAPH_FX_METADATA_KEY] = {"constant": type(value).__name__}
        constants.append(value)
        return placeholder

    for i, node in enumerate(nodes):
        copied = sub.node_copy(node, env.__getitem__)
        copied.name = f"op_{i}"
        if first_op is None:
            first_op = copied
        if node.target is not operator.getitem:
            copied.args, copied.kwargs = fx.node.map_aggregate(
                (copied.args, copied.kwargs), lift
            )
        env[node] = copied
    sub.output(tuple(env[node] for node in outputs))
    gm.add_submodule(name, fx.GraphModule(gm, sub))
    return constants, [env[node] for node in nodes]

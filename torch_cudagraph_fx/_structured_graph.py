# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The graph that printouts and FX's generated code show."""

from __future__ import annotations

import dataclasses
import operator
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

import torch
import torch.fx.graph
import torch.utils._pytree as pytree
from torch_cudagraph_fx._metadata import CUDAGRAPH_FX_METADATA_KEY

_STRUCTURED = "cudagraph_fx_structured"


@runtime_checkable
class PythonOpOverload(Protocol):
    _custom_op: Any
    _custom_op_overload_name: str
    _in_spec: Any
    _out_spec: Any


def _register_display_type(cls: type[Any]) -> None:
    # Name a dataclass by its bare name in generated code, imported as an FX
    # custom builtin.
    existing = torch.fx.graph._custom_builtins.get(cls.__name__)
    if existing is not None and existing.obj is not cls:
        raise RuntimeError(
            f"FX custom builtin name {cls.__name__!r} is already registered "
            "for a different class"
        )
    if existing is None:
        torch.fx.graph._register_custom_builtin(
            cls.__name__, f"from {cls.__module__} import {cls.__name__}", cls
        )


def _constructed(value: Any, graph: torch.fx.Graph) -> Any:
    # FX's generated code tracks the uses of nodes in containers but not in
    # dataclasses, so build each dataclass with a constructor node.
    if type(value) in (tuple, list):
        return type(value)(_constructed(item, graph) for item in value)
    if type(value) is dict:
        return {key: _constructed(item, graph) for key, item in value.items()}
    if not dataclasses.is_dataclass(value) or isinstance(value, type):
        return value
    _register_display_type(type(value))
    fields = {
        field.name: _constructed(getattr(value, field.name), graph)
        for field in dataclasses.fields(value)
    }
    node = graph.call_function(type(value), (), fields)
    node.meta[CUDAGRAPH_FX_METADATA_KEY] = {}
    return node


def _flat_output(spec: pytree.TreeSpec | None) -> bool:
    if spec is None:
        return True
    leaves = [0] * spec.num_leaves
    return spec in (pytree.tree_structure(leaves), pytree.tree_structure(tuple(leaves)))


def _restructures(node: torch.fx.Node) -> bool:
    op = node.target
    if not isinstance(op, PythonOpOverload) or node.meta.get(_STRUCTURED):
        return False
    args, kwargs = pytree.tree_unflatten(list(node.args), op._in_spec)
    return (args, kwargs) != (node.args, node.kwargs) or not _flat_output(op._out_spec)


def structured_graph(graph: torch.fx.Graph) -> torch.fx.Graph:
    """graph, or a copy of it that calls each trace leaf as it was called.

    Node args are flat (for BC). The copy passes each trace leaf the structured
    arguments from in_spec. The leaf's users read its flat outputs, so a single
    result replaces them, and a nested result goes through tree_leaves. Nodes the
    copy adds are not executed, so they have empty cudagraph_fx metadata.
    """
    if not any(_restructures(node) for node in graph.nodes):
        return graph
    structured = deepcopy(graph)
    for node in list(structured.nodes):
        op = node.target
        if not isinstance(op, PythonOpOverload):
            continue
        args, kwargs = pytree.tree_unflatten(list(node.args), op._in_spec)
        node.meta[_STRUCTURED] = True
        with structured.inserting_before(node):
            node.args = _constructed(args, structured)
            node.kwargs = _constructed(kwargs, structured)
        if _flat_output(op._out_spec) or not node.users:
            continue
        users = list(node.users)
        if op._out_spec.is_leaf() and all(u.target is operator.getitem for u in users):
            for user in users:
                user.replace_all_uses_with(node)
                structured.erase_node(user)
            continue
        with structured.inserting_after(node):
            leaves = structured.create_node(
                "call_function", pytree.tree_leaves, (node,), name=f"{node.name}_leaves"
            )
        leaves.meta[CUDAGRAPH_FX_METADATA_KEY] = {}
        for user in users:
            user.replace_input_with(node, leaves)
    return structured

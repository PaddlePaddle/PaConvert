# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import sys
import textwrap

import pytest
from apibase import APIBase

requires_match = pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="Structural pattern matching requires Python 3.10",
)


@pytest.fixture
def convert_source(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def convert(code):
        # The stock conversion helper only writes and converts source. Calling
        # APIBase.run would execute the input/output instead.
        converted = APIBase("Python.match").convert(textwrap.dedent(code))
        assert ">>>>" not in converted
        compile(converted, "converted.py", "exec")
        return converted, ast.parse(converted)

    return convert


def choose_function(tree):
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "choose"
    )


def assert_abs_call(node, argument):
    assert isinstance(node, ast.Call)
    assert (
        ast.dump(node.func)
        == "Attribute(value=Name(id='paddle', ctx=Load()), attr='abs', ctx=Load())"
    )
    assert len(node.args) == 1
    assert isinstance(node.args[0], ast.Name) and node.args[0].id == argument


@requires_match
@pytest.mark.parametrize(
    "pattern,argument,expected_pattern",
    [
        (
            '"group"',
            "tensor",
            "MatchValue(value=Constant(value='group'))",
        ),
        (
            '"group" | "rms"',
            "tensor",
            "MatchOr(patterns=[MatchValue(value=Constant(value='group')), "
            "MatchValue(value=Constant(value='rms'))])",
        ),
        (
            "[head, *tail]",
            "head",
            "MatchSequence(patterns=[MatchAs(name='head'), MatchStar(name='tail')])",
        ),
        (
            '{"tensor": tensor, **rest}',
            "tensor",
            "MatchMapping(keys=[Constant(value='tensor')], "
            "patterns=[MatchAs(name='tensor')], rest='rest')",
        ),
        (
            '"group" as selected',
            "tensor",
            "MatchAs(pattern=MatchValue(value=Constant(value='group')), name='selected')",
        ),
    ],
    ids=["literal", "or-pattern", "sequence-star", "mapping-rest", "as-capture"],
)
def test_match_patterns(convert_source, pattern, argument, expected_pattern):
    _, tree = convert_source(
        "import torch\n"
        "def choose(value, tensor):\n"
        "    match value:\n"
        "        case {}:\n".format(pattern)
        + "            return torch.abs({})\n".format(argument)
        + "        case _:\n"
        "            return None\n"
    )
    match = choose_function(tree).body[0]
    assert isinstance(match, ast.Match)
    assert isinstance(match.subject, ast.Name) and match.subject.id == "value"
    assert len(match.cases) == 2
    assert ast.dump(match.cases[0].pattern) == expected_pattern
    assert match.cases[0].guard is None
    assert_abs_call(match.cases[0].body[0].value, argument)
    assert ast.dump(match.cases[1].pattern) == "MatchAs()"
    assert ast.dump(match.cases[1].body[0]) == "Return(value=Constant(value=None))"


@requires_match
def test_class_pattern_and_guard(convert_source):
    _, tree = convert_source(
        """
        import torch

        class Point:
            __match_args__ = ("x", "y")

        def choose(value):
            match value:
                case Point(x, y=vertical) if x is not None and vertical > 0:
                    return torch.abs(x)
                case _:
                    return None
        """
    )
    match = choose_function(tree).body[0]
    case = match.cases[0]
    assert ast.dump(case.pattern) == (
        "MatchClass(cls=Name(id='Point', ctx=Load()), "
        "patterns=[MatchAs(name='x')], kwd_attrs=['y'], "
        "kwd_patterns=[MatchAs(name='vertical')])"
    )
    assert ast.dump(case.guard) == (
        "BoolOp(op=And(), values=[Compare(left=Name(id='x', ctx=Load()), "
        "ops=[IsNot()], comparators=[Constant(value=None)]), "
        "Compare(left=Name(id='vertical', ctx=Load()), ops=[Gt()], "
        "comparators=[Constant(value=0)])])"
    )
    assert_abs_call(case.body[0].value, "x")


@requires_match
def test_nested_match_and_converted_guard(convert_source):
    _, tree = convert_source(
        """
        import torch

        def choose(value):
            match value:
                case {"tensor": tensor}:
                    match tensor:
                        case selected if torch.is_nonzero(selected):
                            return torch.abs(selected)
                        case _:
                            return None
                case _:
                    return None
        """
    )
    outer = choose_function(tree).body[0]
    assert len(outer.cases[0].body) == 1
    inner = outer.cases[0].body[0]
    assert isinstance(inner, ast.Match)
    assert isinstance(inner.subject, ast.Name) and inner.subject.id == "tensor"
    assert ast.dump(inner.cases[0].pattern) == "MatchAs(name='selected')"
    guard = inner.cases[0].guard
    assert isinstance(guard, ast.Call) and guard.func.attr == "item"
    cast = guard.func.value
    assert isinstance(cast, ast.Call) and cast.func.attr == "astype"
    assert isinstance(cast.func.value, ast.Name) and cast.func.value.id == "selected"
    assert ast.dump(cast.args[0]) == "Constant(value='bool')"
    assert_abs_call(inner.cases[0].body[0].value, "selected")


@requires_match
def test_case_local_auxiliary_statements(convert_source):
    _, tree = convert_source(
        """
        import torch

        def choose(value):
            match value:
                case {"tensor": tensor}:
                    return torch.slogdet(tensor)
                case _:
                    return None
        """
    )
    function = choose_function(tree)
    # The temporary uses a pattern capture, so it must not be hoisted before
    # the match or placed in another case.
    assert len(function.body) == 1
    match = function.body[0]
    assert isinstance(match, ast.Match)
    assert len(match.cases[0].body) == 2
    temporary, result = match.cases[0].body
    assert ast.dump(temporary) == (
        "Assign(targets=[Name(id='res', ctx=Store())], "
        "value=Call(func=Attribute(value=Attribute(value=Name(id='paddle', "
        "ctx=Load()), attr='linalg', ctx=Load()), attr='slogdet', ctx=Load()), "
        "args=[Name(id='tensor', ctx=Load())], keywords=[]))"
    )
    assert isinstance(result, ast.Return) and isinstance(result.value, ast.Tuple)
    assert len(result.value.elts) == 2
    assert ast.dump(result.value.elts[0]) == (
        "Subscript(value=Name(id='res', ctx=Load()), slice=Constant(value=0), ctx=Load())"
    )
    assert len(match.cases[1].body) == 1
    assert ast.dump(match.cases[1].body[0]) == "Return(value=Constant(value=None))"


@requires_match
def test_guard_auxiliary_requires_manual_conversion(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    converted = APIBase("Python.match").convert(
        textwrap.dedent(
            """
            import torch

            def choose(value):
                match value:
                    case {"tensor": tensor} if torch.slogdet(tensor)[0] > 0:
                        return torch.abs(tensor)
                    case _:
                        return None
            """
        )
    )
    # A guard runs after pattern binding and before the case body. A mapping
    # requiring statements cannot be hoisted before the match or into its body.
    assert ">>>>" in converted
    assert "torch.slogdet(tensor)" in converted
    assert "paddle.linalg.slogdet" not in converted
    assert "res =" not in converted
    assert "paddle.abs(tensor)" in converted
    assert "convert torch.slogdet to Paddle is not supported currently" in caplog.text


def test_ordinary_syntax_still_converts(convert_source):
    converted, tree = convert_source(
        """
        import torch

        def choose(value):
            if value is not None:
                return torch.abs(value)
            return None
        """
    )
    function = choose_function(tree)
    assert isinstance(function.body[0], ast.If)
    assert_abs_call(function.body[0].body[0].value, "value")
    assert ast.dump(function.body[1]) == "Return(value=Constant(value=None))"
    assert "match " not in converted

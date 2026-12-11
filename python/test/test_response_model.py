# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.



import pytest

pytest.importorskip("tritonserver._c.triton_bindings")

from types import SimpleNamespace

from tritonserver._api._model import Model
from tritonserver._api._request import InferenceRequest
from tritonserver._api._response import InferenceResponse


class _FakeResponse:
    model = ("echo", 1)
    id = "r1"
    parameter_count = 0
    output_count = 0

    def throw_if_response_error(self):
        pass


def test_response_does_not_mutate_callers_model():
    # A handle created as server.model("echo") has version -1 (latest). Consuming a
    # response must not pin that shared handle to the version that served it.
    model = Model.__new__(Model)
    model.name, model.version, model.state, model.reason = "echo", -1, None, None
    request = SimpleNamespace(id="r1")
    inference_request = SimpleNamespace(output_memory_type=None)

    result = InferenceResponse._from_tritonserver_inference_response(
        model, request, inference_request, _FakeResponse(), 0
    )

    assert result.model.name == "echo"
    assert result.model.version == 1
    assert model.version == -1
    assert result.model is not model

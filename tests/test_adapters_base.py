"""Every adapter has what the daemon calls on one (AdapterProtocol)."""
from __future__ import annotations

from companion.adapters.base import AdapterProtocol
from companion.adapters.observe_adapter import ObserveAdapter
from companion.adapters.sdk_adapter import SDKAdapter


def test_sdk_adapter_conforms_to_adapter_protocol():
    assert isinstance(SDKAdapter(), AdapterProtocol)


def test_observe_adapter_conforms_to_adapter_protocol():
    assert isinstance(ObserveAdapter(), AdapterProtocol)

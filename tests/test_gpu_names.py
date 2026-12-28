# This file is part of nvitop, the interactive NVIDIA-GPU process viewer.
# License: GNU GPL version 3.

"""Tests for GPU display name configuration."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

from nvitop.gpu_names import (
    DEFAULT_TEMPLATE,
    GPU_NAME_MAXLEN,
    GpuNameConfig,
    GpuNameConfigError,
    load_gpu_name_config,
    model_from_name,
)


if TYPE_CHECKING:
    from pathlib import Path


UUID = 'GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'


class FakeDevice:
    """Minimal physical GPU stand-in with PCIe link values."""

    def __init__(
        self,
        uuid: str = UUID,
        index: int = 0,
        width: int | None = 16,
        generation: int | None = 3,
        speed_mbps: int | None = 8000,
    ) -> None:
        """Create a fake device with optional PCIe link values."""
        self._uuid = uuid
        self.index = index
        self._width = width
        self._generation = generation
        self._speed = speed_mbps

    def uuid(self) -> str:
        """Return the fake GPU UUID."""
        return self._uuid

    def pcie_link_width(self) -> int | None:
        """Return the fake PCIe link width."""
        return self._width

    def pcie_link_generation(self) -> int | None:
        """Return the fake PCIe link generation."""
        return self._generation

    def pcie_link_speed(self) -> int | None:
        """Return the fake PCIe link speed in Mbps."""
        return self._speed


class FakeSnapshot:
    """Minimal device snapshot stand-in."""

    def __init__(
        self,
        name: str = 'NVIDIA GeForce RTX 4090',
        bus_id: str = '00000000:01:00.0',
    ) -> None:
        """Create a fake snapshot with a raw name and PCI bus ID."""
        self.name = name
        self.bus_id = bus_id


def _write_json(path: Path, data: object) -> str:
    """Write JSON configuration data and return its path."""
    config_path = os.path.join(path, 'gpu-names.json')
    with open(config_path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle)
    return config_path


def _write_raw(path: Path, text: str) -> str:
    """Write raw configuration text and return its path."""
    config_path = os.path.join(path, 'gpu-names.json')
    with open(config_path, 'w', encoding='utf-8') as handle:
        handle.write(text)
    return config_path


def _load(path: Path, data: object) -> GpuNameConfig:
    """Write and load JSON configuration data."""
    return load_gpu_name_config(_write_json(path, data))


def _load_raw(path: Path, text: str) -> GpuNameConfig:
    """Write and load raw configuration text."""
    return load_gpu_name_config(_write_raw(path, text))


def _config_with_template(path: Path, template: str) -> GpuNameConfig:
    """Load a config with a template and one shorthand identifier."""
    return _load(path, {'template': template, 'gpus': {UUID: 'g1'}})


def test_default_template_and_shorthand_identifier(tmp_path: Path) -> None:
    """A shorthand entry uses the default identifier/model/PCIe template."""
    config = _load(tmp_path, {'gpus': {UUID: 'g1'}})
    assert config.template == DEFAULT_TEMPLATE
    entry = config.entry_for(UUID)
    assert entry is not None
    assert entry.identifier == 'g1'
    assert entry.name is None
    display = config.display_name(entry, FakeDevice(), FakeSnapshot())
    assert display == 'g1 - RTX 4090 x16'
    assert len(display) <= GPU_NAME_MAXLEN


def test_template_pcie_fields(tmp_path: Path) -> None:
    """PCIe width, generation, speed, mode and bus fields render from NVML values."""
    device = FakeDevice(width=4, generation=3, speed_mbps=8000)
    snapshot = FakeSnapshot()

    config = _config_with_template(tmp_path, '{id} {pcie} {link_width}/{link_gen}')
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, device, snapshot) == 'g1 x4 Gen3 4/3'

    config = _config_with_template(tmp_path, '{id} {link_width}/{link_gen}')
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, device, snapshot) == 'g1 4/3'

    config = _config_with_template(tmp_path, '{id} {link_speed}')
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, device, snapshot) == 'g1 8.0 GT/s PCIe'

    config = _config_with_template(tmp_path, '{id} {bus_id}')
    entry = config.entry_for(UUID)
    assert entry is not None
    display = config.display_name(entry, device, snapshot)
    assert display == 'g1 00000000:01:00.0'
    assert len(display) == GPU_NAME_MAXLEN

    config = _config_with_template(tmp_path, '{id} #{index}')
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, FakeDevice(index=5), snapshot) == 'g1 #5'


def test_missing_pcie_values(tmp_path: Path) -> None:
    """Unavailable PCIe values leave link fields empty."""
    device = FakeDevice(width=None, generation=None, speed_mbps=None)
    snapshot = FakeSnapshot()

    for template, expected in (
        ('{id} - {model}{link}', 'g1 - RTX 4090'),
        ('{id}{link}', 'g1'),
        ('{id}{pcie}', 'g1'),
        ('{id}{link_speed}', 'g1'),
    ):
        config = _config_with_template(tmp_path, template)
        entry = config.entry_for(UUID)
        assert entry is not None
        assert config.display_name(entry, device, snapshot) == expected


def test_explicit_name_wins(tmp_path: Path) -> None:
    """An explicit display name takes precedence over the template."""
    config = _load(
        tmp_path,
        {
            'template': '{id} - {model}',
            'gpus': {UUID: {'id': 'g1', 'name': 'custom-gpu'}},
        },
    )
    entry = config.entry_for(UUID)
    assert entry is not None
    assert entry.identifier == 'g1'
    assert entry.name == 'custom-gpu'
    assert config.display_name(entry, FakeDevice(width=None), FakeSnapshot()) == 'custom-gpu'

    config = _load(tmp_path, {'gpus': {UUID: {'name': 'debug-gpu'}}})
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, FakeDevice(), FakeSnapshot()) == 'debug-gpu'


def test_template_truncation(tmp_path: Path) -> None:
    """Template results fit 19 columns and keep the identifier prefix."""
    config = _load(
        tmp_path,
        {'template': '{id} - {model}{link}', 'gpus': {UUID: 'gpu-01'}},
    )
    entry = config.entry_for(UUID)
    assert entry is not None
    display = config.display_name(entry, FakeDevice(), FakeSnapshot())
    assert display == 'gpu-01 - RTX 4090..'
    assert len(display) == GPU_NAME_MAXLEN


def test_explicit_name_length(tmp_path: Path) -> None:
    """Explicit names are limited to 19 display columns."""
    config = _load(tmp_path, {'gpus': {UUID: {'name': 'a' * GPU_NAME_MAXLEN}}})
    entry = config.entry_for(UUID)
    assert entry is not None
    assert config.display_name(entry, FakeDevice(), FakeSnapshot()) == 'a' * GPU_NAME_MAXLEN

    with pytest.raises(GpuNameConfigError):
        _load(tmp_path, {'gpus': {UUID: {'name': 'a' * (GPU_NAME_MAXLEN + 1)}}})

    with pytest.raises(GpuNameConfigError):
        _load(tmp_path, {'gpus': {UUID: {'name': '漢' * 10}}})


def test_model_from_name() -> None:
    """NVML product names are reduced to the model portion."""
    assert model_from_name('NVIDIA GeForce RTX 4090') == 'RTX 4090'
    assert model_from_name('NVIDIA RTX A6000') == 'RTX A6000'
    assert model_from_name('GeForce GTX 1080') == 'GTX 1080'


def test_missing_file(tmp_path: Path) -> None:
    """A missing configuration file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_gpu_name_config(os.path.join(tmp_path, 'missing.json'))


def test_invalid_json(tmp_path: Path) -> None:
    """Malformed JSON is reported as GpuNameConfigError."""
    with pytest.raises(GpuNameConfigError):
        _load_raw(tmp_path, '{not json')


def test_invalid_schema(tmp_path: Path) -> None:
    """Malformed configuration structures are rejected."""
    bad_configs = (
        [],
        {},
        {'gpus': 'x'},
        {'template': 5, 'gpus': {}},
        {'gpus': {}, 'unknown': 1},
        {'gpus': {'': 'g1'}},
        {'gpus': {UUID: ''}},
        {'gpus': {UUID: []}},
        {'gpus': {UUID: {'id': ''}}},
        {'gpus': {UUID: {'name': ''}}},
        {'gpus': {UUID: {'id': 1}}},
        {'gpus': {UUID: {'id': 'g1', 'extra': 'x'}}},
        {'gpus': {UUID: {'id': 'g1', 'name': 2}}},
        {'gpus': {UUID: {'id': 'g1', 'name': 'a' * (GPU_NAME_MAXLEN + 1)}}},
    )
    for data in bad_configs:
        with pytest.raises(GpuNameConfigError):
            _load(tmp_path, data)


def test_invalid_template(tmp_path: Path) -> None:
    """Unknown fields, malformed braces and bad format specs are rejected."""
    for template in ('', '{unknown}', '{id', '{id:zz}'):
        with pytest.raises(GpuNameConfigError):
            _config_with_template(tmp_path, template)

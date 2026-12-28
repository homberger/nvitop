# This file is part of nvitop, the interactive NVIDIA-GPU process viewer.
# License: GNU GPL version 3.

"""Load and render custom GPU display names from a JSON configuration file.

Configuration entries are keyed by the immutable NVML GPU UUID. An entry can
supply an identifier for the configured template or an explicit display name.
Display names fit the 19-character name column of the device panel.
"""

from __future__ import annotations

import json
import os
import string
from typing import Any

from nvitop.tui.library.utils import cut_string
from nvitop.tui.library.widestring import WideString


__all__ = [
    'DEFAULT_TEMPLATE',
    'GPU_NAME_MAXLEN',
    'TEMPLATE_FIELDS',
    'GpuNameConfig',
    'GpuNameConfigError',
    'GpuNameEntry',
    'default_config_path',
    'load_gpu_name_config',
]

DEFAULT_TEMPLATE: str = '{id} - {model}{link}'
GPU_NAME_MAXLEN: int = 19
TEMPLATE_FIELDS: frozenset[str] = frozenset(
    {
        'id',
        'uuid',
        'index',
        'name',
        'model',
        'link',
        'link_width',
        'link_speed',
        'link_gen',
        'pcie',
        'bus_id',
    },
)
_PCIE_TEMPLATE_FIELDS = frozenset({'link', 'link_width', 'link_speed', 'link_gen', 'pcie'})
_TEMPLATE_SAMPLE: dict[str, str] = {
    'id': 'gpu-0',
    'uuid': 'GPU-00000000-0000-0000-0000-000000000000',
    'index': '0',
    'name': 'NVIDIA RTX 4090',
    'model': 'RTX 4090',
    'link': ' x16',
    'link_width': '16',
    'link_speed': '8.0 GT/s PCIe',
    'link_gen': '3',
    'pcie': 'x16 Gen3',
    'bus_id': '00000000:01:00.0',
}


class GpuNameConfigError(ValueError):
    """Raised when a GPU display name configuration file is malformed."""


class GpuNameEntry:
    """A configured GPU identifier and/or explicit display name."""

    def __init__(self, identifier: str | None = None, name: str | None = None) -> None:
        """Create an entry with a configured identifier and/or display name."""
        self.identifier = identifier
        self.name = name


class GpuNameConfig:
    """A validated GPU display name configuration."""

    def __init__(self, template: str, gpus: dict[str, GpuNameEntry]) -> None:
        """Build a validated configuration from a template and GPU entries."""
        self.template = template
        self.template_fields = _parse_template_fields(template)
        self.gpus = gpus

    def entry_for(self, uuid: str) -> GpuNameEntry | None:
        """Return the configured entry for a GPU UUID, or ``None``."""
        return self.gpus.get(uuid)

    def display_name(self, entry: GpuNameEntry, device: Any, snapshot: Any) -> str:
        """Render the display name for a configured physical GPU."""
        if entry.name is not None:
            return cut_string(entry.name, maxlen=GPU_NAME_MAXLEN, padstr='..', align='left')

        raw_name = str(snapshot.name)
        fields: dict[str, str] = {
            'id': entry.identifier or '',
            'uuid': str(device.uuid()),
            'index': str(device.index),
            'name': raw_name,
            'model': model_from_name(raw_name),
            'bus_id': str(snapshot.bus_id),
        }

        width = ''
        generation = ''
        if self.template_fields.intersection({'link', 'link_width', 'link_gen', 'pcie'}):
            width = _nvml_int_string(device.pcie_link_width())
            generation = _nvml_int_string(device.pcie_link_generation())
        speed = ''
        if 'link_speed' in self.template_fields:
            speed = _nvml_speed_string(device.pcie_link_speed())

        fields.update(
            {
                'link_width': width,
                'link_gen': generation,
                'link_speed': speed,
                'link': f' x{width}' if width else '',
                'pcie': (
                    f'x{width} Gen{generation}'
                    if width and generation
                    else (f'x{width}' if width else '')
                ),
            },
        )

        try:
            display = self.template.format(**fields)
        except (KeyError, ValueError, IndexError):
            display = entry.identifier or ''

        return cut_string(display, maxlen=GPU_NAME_MAXLEN, padstr='..', align='left')


def default_config_path() -> str:
    """Return the default GPU display name configuration path."""
    config_home = os.environ.get('XDG_CONFIG_HOME') or os.path.join(
        os.path.expanduser('~'),
        '.config',
    )
    return os.path.join(config_home, 'nvitop', 'gpu-names.json')


def load_gpu_name_config(path: str) -> GpuNameConfig:
    """Load and validate a GPU display name configuration file.

    Raises ``FileNotFoundError`` if *path* does not exist.
    Raises ``GpuNameConfigError`` if the file cannot be read or is malformed.
    """
    try:
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise GpuNameConfigError(f'{path}: invalid JSON: {exc}') from exc
    except OSError as exc:
        raise GpuNameConfigError(f'{path}: cannot read configuration: {exc}') from exc

    return _parse_config(data)


def model_from_name(raw_name: str) -> str:
    """Strip the vendor and product-line prefixes from an NVML device name."""
    model = raw_name
    for prefix in ('NVIDIA ', 'GeForce '):
        if model.startswith(prefix):
            model = model[len(prefix) :]
    return model


def _parse_config(data: Any) -> GpuNameConfig:
    if not isinstance(data, dict):
        raise GpuNameConfigError('The configuration root must be a JSON object.')

    unknown_keys = set(data).difference({'template', 'gpus'})
    if unknown_keys:
        raise GpuNameConfigError(f'Unknown configuration key(s): {sorted(unknown_keys)}.')

    template = data.get('template', DEFAULT_TEMPLATE)
    if not isinstance(template, str):
        raise GpuNameConfigError('The template value must be a string.')

    raw_gpus = data.get('gpus')
    if not isinstance(raw_gpus, dict):
        raise GpuNameConfigError('The gpus value must be a JSON object keyed by GPU UUID.')

    gpus: dict[str, GpuNameEntry] = {}
    for uuid, raw_entry in raw_gpus.items():
        if not isinstance(uuid, str) or not uuid.strip():
            raise GpuNameConfigError('GPU UUID keys must be non-empty strings.')
        gpus[uuid] = _parse_entry(uuid, raw_entry)

    return GpuNameConfig(template, gpus)


def _parse_entry(uuid: str, raw_entry: Any) -> GpuNameEntry:
    if isinstance(raw_entry, str):
        if not raw_entry.strip():
            raise GpuNameConfigError(f'The entry for {uuid!r} has an empty identifier.')
        return GpuNameEntry(identifier=raw_entry)

    if not isinstance(raw_entry, dict):
        raise GpuNameConfigError(
            f'The entry for {uuid!r} must be a string or an object with an id or name field.',
        )

    unknown_keys = set(raw_entry).difference({'id', 'name'})
    if unknown_keys:
        raise GpuNameConfigError(
            f'The entry for {uuid!r} has unknown key(s): {sorted(unknown_keys)}.',
        )

    identifier = raw_entry.get('id')
    name = raw_entry.get('name')
    if identifier is not None and (not isinstance(identifier, str) or not identifier.strip()):
        raise GpuNameConfigError(f'The id for {uuid!r} must be a non-empty string.')
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise GpuNameConfigError(f'The name for {uuid!r} must be a non-empty string.')
    if identifier is None and name is None:
        raise GpuNameConfigError(f'The entry for {uuid!r} must specify an id or a name.')

    if name is not None and len(WideString(name)) > GPU_NAME_MAXLEN:
        raise GpuNameConfigError(
            f'The explicit display name for {uuid!r} exceeds {GPU_NAME_MAXLEN} characters.',
        )

    return GpuNameEntry(identifier=identifier, name=name)


def _parse_template_fields(template: str) -> frozenset[str]:
    if not isinstance(template, str) or not template.strip():
        raise GpuNameConfigError('The template must be a non-empty string.')

    fields: set[str] = set()
    try:
        formatter_fields = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise GpuNameConfigError(f'Invalid template {template!r}: {exc}') from exc

    for _, field_name, _, _ in formatter_fields:
        if field_name is None:
            continue
        if not field_name.isidentifier() or field_name not in TEMPLATE_FIELDS:
            raise GpuNameConfigError(
                f'Unknown template field {field_name!r}. '
                f'Available fields: {sorted(TEMPLATE_FIELDS)}.',
            )
        fields.add(field_name)

    try:
        template.format(**_TEMPLATE_SAMPLE)
    except (KeyError, ValueError, IndexError) as exc:
        raise GpuNameConfigError(f'Invalid template {template!r}: {exc}') from exc

    return frozenset(fields)


def _nvml_int_string(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return str(value)
    return ''


def _nvml_speed_string(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return f'{value / 1000:.1f} GT/s PCIe'
    return ''

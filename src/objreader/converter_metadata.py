"""Instrument metadata builders for the converters here: settings and device states an ingest records.

A converter reads a pile of loosely-typed header fields and has to turn them into
`SettingInput`s and `DeviceStateInput`s. The server enforces that a `SettingInput` fills
exactly one of its four value slots and that a device carries at least one setting; what
these helpers add is the convenience an absent header field needs: `setting` and `device`
return ``None`` when there is nothing to say, and `settings` / `devices` drop the ``None``s,
so no device ends up asserting ``model = "None"``.

Used to be ``mikro.metadata``; it is converter tooling, not client API, so it lives here.

    devices(
        device("objective", "OBJECTIVE",
               setting("magnification", number=60.0),
               setting("immersion", string="Oil")),
        device("camera", "DETECTOR", setting("exposure", quantity="50 ms")),
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from kanne.scalars import GenericQuantity

if TYPE_CHECKING:
    from mikro.api.schema import (
        DeviceStateInput,
        EdgeBeamInput,
        ElementStateInput,
        LightEdgeInput,
        OpticalElementInput,
        OptikitStateInput,
        SettingInput,
    )

__all__ = ["InstrumentPath", "device", "devices", "merge_states", "setting", "settings", "text"]


def text(value: object) -> str | None:
    """A None-safe string, unwrapping enums and decoding fixed-width byte fields.

    An enum serialises as ``"UnitsLength.MICROMETER"`` rather than ``"µm"``; a NUL-padded char
    field out of a binary header yields the text followed by sixty NULs; an empty or
    whitespace-only string becomes a setting that says nothing. All three are quiet, so all
    three are handled here.
    """
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        value = value.item()
    if isinstance(value, bytes):
        # Fixed-width char fields are NUL-padded; truncating at the first NUL is what the format means.
        value = value.split(b"\x00")[0].decode("latin-1", "replace")
    rendered = str(getattr(value, "value", value)).strip()
    return rendered or None


def setting(
    name: str,
    *,
    quantity: str | GenericQuantity | None = None,
    number: float | None = None,
    string: str | None = None,
    flag: bool | None = None,
) -> SettingInput | None:
    """One named value, or ``None`` when there is no value to name.

    Raises:
        ValueError: If more than one value slot is filled (the server refuses it too).
    """
    from mikro.api.schema import SettingInput

    filled = [v for v in (quantity, number, string, flag) if v is not None]
    if len(filled) > 1:
        raise ValueError(f"setting {name!r} fills {len(filled)} value slots, not 1: a SettingInput carries exactly one of quantity/number/string/flag")
    if not filled:
        return None
    return SettingInput(
        name=name,
        # A `GenericQuantity` is a pint-backed scalar, not a plain string; the wire rejects the bare `"50 ms"`.
        quantity=None if quantity is None else GenericQuantity(quantity),
        number=number,
        text=string,
        flag=flag,
    )


def settings(*items: SettingInput | None) -> list[SettingInput]:
    """The settings that actually carry a value."""
    return [item for item in items if item is not None]


def device(label: str, kind: str, *items: SettingInput | None) -> DeviceStateInput | None:
    """A device state, or ``None`` when the file said nothing about it."""
    from mikro.api.schema import DeviceStateInput

    kept = settings(*items)
    if not kept:
        return None
    return DeviceStateInput(label=label, kind=kind, settings=tuple(kept))


def devices(*items: DeviceStateInput | None) -> list[DeviceStateInput]:
    """The device states that actually say something."""
    return [item for item in items if item is not None]


@dataclass
class InstrumentPath:
    """An instrument graph and how one acquisition set it, built together.

    The graph is hashed into the instrument, so it holds only hardware; values that
    change per acquisition (gain, pinhole size, beams) go into the state. An edge
    cannot name a port its element lacks, nor a state an element the graph lacks.
    """

    model: str = ""
    elements: list[OpticalElementInput] = field(default_factory=list)
    edges: list[LightEdgeInput] = field(default_factory=list)
    states: list[ElementStateInput] = field(default_factory=list)
    beams: list[EdgeBeamInput] = field(default_factory=list)

    def add(
        self, element: OpticalElementInput, *items: SettingInput | None, **slots: Any
    ) -> OpticalElementInput:
        """Add an element; `items` and `slots` are how this acquisition set it."""
        from mikro.api.schema import ElementStateInput

        self.elements.append(element)
        kept = settings(*items)
        slots = {k: v for k, v in slots.items() if v is not None}
        if kept or slots:
            self.states.append(
                ElementStateInput(element=element.id, settings=tuple(kept), **slots)
            )
        return element

    def hop(
        self,
        source: tuple[str, str] | None,
        target: tuple[str, str],
        beam: dict[str, Any] | None = None,
        medium: str = "AIR",
    ) -> None:
        """Join two ports; `beam` is the light on the edge (wavelength, mode_hint)."""
        from mikro.api.schema import EdgeBeamInput, LightEdgeInput

        if source is None:
            return
        edge = f"{source[0]}:{source[1]}->{target[0]}:{target[1]}"
        self.edges.append(
            LightEdgeInput(
                id=edge,
                source_element_id=source[0],
                source_port_id=source[1],
                target_element_id=target[0],
                target_port_id=target[1],
                medium=medium,
            )
        )
        light = {k: v for k, v in (beam or {}).items() if v is not None}
        if light:
            self.beams.append(EdgeBeamInput(edge=edge, **light))

    def implied(self, label: str) -> str:
        return f"{label} (implied)"

    @property
    def implied_note(self) -> str:
        return f"implied by {self.model}"

    def state(self, **rest: Any) -> OptikitStateInput | None:
        """The microscope state naming this graph inline; None with nothing to join."""
        from mikro.api.schema import InstrumentInput, OptikitStateInput

        if len(self.elements) < 2 or not self.edges:
            return None
        return OptikitStateInput(
            instrument_graph=InstrumentInput(elements=self.elements, edges=self.edges),
            elements=tuple(self.states),
            beams=tuple(self.beams),
            **{k: v for k, v in rest.items() if v is not None},
        )


def merge_states(*states: OptikitStateInput | None) -> OptikitStateInput | None:
    """One state from several; a later state's set fields win."""
    kept = [state for state in states if state is not None]
    if not kept:
        return None
    merged = kept[0]
    for state in kept[1:]:
        merged = merged.model_copy(
            update={name: getattr(state, name) for name in state.model_fields_set}
        )
    return merged

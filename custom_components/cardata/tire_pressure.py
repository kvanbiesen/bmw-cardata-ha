# Copyright (c) 2026, cooki371
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.


"""Tire pressure compared with the target pressure BMW reports for each wheel."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from homeassistant.components.binary_sensor import BinarySensorDeviceClass, BinarySensorEntity
from homeassistant.components.sensor import RestoreSensor, SensorDeviceClass, SensorStateClass
from homeassistant.const import UnitOfPressure
from homeassistant.core import callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.util.unit_conversion import PressureConverter

from .coordinator import CardataCoordinator
from .entity import CardataEntity
from .sensor_helpers import get_display_precision, map_unit_to_ha

# A wheel counts as low once it is this share below its target. The car's own
# warning comes later, so this leaves time to top up.
TIRE_PRESSURE_LOW_FRACTION = 0.10

DESC_TIRE_PRESSURE_LOW = "vehicle.chassis.tirePressureLow"

_WHEELS = {
    "front_left": "vehicle.chassis.axle.row1.wheel.left.tire",
    "front_right": "vehicle.chassis.axle.row1.wheel.right.tire",
    "rear_left": "vehicle.chassis.axle.row2.wheel.left.tire",
    "rear_right": "vehicle.chassis.axle.row2.wheel.right.tire",
}

# Derived descriptor of a wheel's deviation -> wheel
TIRE_DEVIATION_DESCRIPTORS = {f"{prefix}.pressureDeviation": wheel for wheel, prefix in _WHEELS.items()}

# BMW descriptor (pressure or target) -> derived descriptor of the same wheel
TIRE_SOURCE_DESCRIPTORS = {
    f"{prefix}.{name}": f"{prefix}.pressureDeviation"
    for prefix in _WHEELS.values()
    for name in ("pressure", "pressureTarget")
}


def _read_kpa(coordinator: CardataCoordinator, vin: str, descriptor: str) -> float | None:
    """Return a pressure in kPa, or None when there is no usable reading."""
    state = coordinator.get_state(vin, descriptor)
    if state is None or isinstance(state.value, bool):
        return None
    try:
        value = float(state.value)
    except (TypeError, ValueError):
        return None
    # The vehicle card also takes zero for a missing reading.
    if not math.isfinite(value) or value <= 0:
        return None
    unit = map_unit_to_ha(state.unit, descriptor)
    if unit not in PressureConverter.VALID_UNITS:
        return None
    return PressureConverter.convert(value, unit, UnitOfPressure.KPA)


def read_wheel(coordinator: CardataCoordinator, vin: str, wheel: str) -> tuple[float, float] | None:
    """Return a wheel's pressure and target in kPa, or None unless both are known."""
    prefix = _WHEELS[wheel]
    pressure = _read_kpa(coordinator, vin, f"{prefix}.pressure")
    target = _read_kpa(coordinator, vin, f"{prefix}.pressureTarget")
    if pressure is None or target is None:
        return None
    return pressure, target


class CardataTireDeviationSensor(CardataEntity, RestoreSensor):
    """How far a wheel is above (+) or below (-) its target pressure."""

    _attr_should_poll = False
    _attr_device_class = SensorDeviceClass.PRESSURE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_native_unit_of_measurement = UnitOfPressure.KPA
    _attr_suggested_display_precision = get_display_precision(SensorDeviceClass.PRESSURE)
    _attr_icon = "mdi:car-tire-alert"

    def __init__(self, coordinator: CardataCoordinator, vin: str, descriptor: str) -> None:
        super().__init__(coordinator, vin, descriptor)
        self._wheel = TIRE_DEVIATION_DESCRIPTORS[descriptor]
        self._base_name = f"Tire pressure deviation ({self._wheel.replace('_', ' ')})"
        self._update_name(write_state=False)
        self._attr_native_value: float | None = None
        self._unsubscribe: Callable[[], None] | None = None

    async def async_added_to_hass(self) -> None:
        """Restore the last value and subscribe to updates."""
        await super().async_added_to_hass()
        last_data = await self.async_get_last_sensor_data()
        if last_data is not None and isinstance(last_data.native_value, (int, float)):
            self._attr_native_value = float(last_data.native_value)
        self._unsubscribe = async_dispatcher_connect(self.hass, self._coordinator.signal_update, self._handle_update)
        self._refresh()

    async def async_will_remove_from_hass(self) -> None:
        """Unsubscribe from updates."""
        await super().async_will_remove_from_hass()
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None

    @callback
    def _handle_update(self, vin: str, descriptor: str) -> None:
        """Follow the pressure and the target of this wheel."""
        if vin == self._vin and TIRE_SOURCE_DESCRIPTORS.get(descriptor) == self._descriptor:
            self._refresh()

    @callback
    def _refresh(self) -> None:
        """Recalculate, keeping the last value while a reading is missing."""
        reading = read_wheel(self._coordinator, self._vin, self._wheel)
        if reading is None:
            return
        pressure, target = reading
        value = round(pressure - target, 1)
        if value != self._attr_native_value:
            self._attr_native_value = value
            self.async_write_ha_state()


class CardataTirePressureLowSensor(CardataEntity, RestoreEntity, BinarySensorEntity):
    """On while at least one wheel is clearly below its target pressure."""

    _attr_should_poll = False
    _attr_device_class = BinarySensorDeviceClass.PROBLEM
    _attr_icon = "mdi:car-tire-alert"

    def __init__(self, coordinator: CardataCoordinator, vin: str) -> None:
        super().__init__(coordinator, vin, DESC_TIRE_PRESSURE_LOW)
        self._base_name = "Tire pressure low"
        self._update_name(write_state=False)
        self._attr_is_on: bool | None = None
        self._low_wheels: set[str] = set()
        self._unsubscribe: Callable[[], None] | None = None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """List the wheels that are low."""
        return {
            "low_tires": [wheel for wheel in _WHEELS if wheel in self._low_wheels],
            "threshold_percent": round(TIRE_PRESSURE_LOW_FRACTION * 100),
        }

    async def async_added_to_hass(self) -> None:
        """Restore the last state and subscribe to updates."""
        await super().async_added_to_hass()
        last_state = await self.async_get_last_state()
        if last_state is not None and last_state.state in ("on", "off"):
            self._attr_is_on = last_state.state == "on"
            self._low_wheels = set(_WHEELS) & set(last_state.attributes.get("low_tires") or ())
        self._unsubscribe = async_dispatcher_connect(self.hass, self._coordinator.signal_update, self._handle_update)
        self._refresh()

    async def async_will_remove_from_hass(self) -> None:
        """Unsubscribe from updates."""
        await super().async_will_remove_from_hass()
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None

    @callback
    def _handle_update(self, vin: str, descriptor: str) -> None:
        """Follow the pressures and targets of all wheels."""
        if vin == self._vin and descriptor in TIRE_SOURCE_DESCRIPTORS:
            self._refresh()

    @callback
    def _refresh(self) -> None:
        """Check every wheel; one without a reading keeps its last verdict."""
        low = set(self._low_wheels)
        known = False
        for wheel in _WHEELS:
            reading = read_wheel(self._coordinator, self._vin, wheel)
            if reading is None:
                continue
            known = True
            pressure, target = reading
            if pressure < target * (1 - TIRE_PRESSURE_LOW_FRACTION):
                low.add(wheel)
            else:
                low.discard(wheel)
        if not known or (self._attr_is_on == bool(low) and low == self._low_wheels):
            return
        self._low_wheels = low
        self._attr_is_on = bool(low)
        self.async_write_ha_state()

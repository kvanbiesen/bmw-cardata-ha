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

"""Tests for the tire pressure deviation and low pressure sensors."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
from homeassistant.core import State
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.util.unit_system import US_CUSTOMARY_SYSTEM
from pytest_homeassistant.common import (
    MockConfigEntry,
    MockEntityPlatform,
    mock_restore_cache_with_extra_data,
)

from custom_components.cardata import binary_sensor as binary_module, sensor as sensor_module
from custom_components.cardata.const import DOMAIN
from custom_components.cardata.coordinator import CardataCoordinator
from custom_components.cardata.descriptor_state import DescriptorState
from custom_components.cardata.tire_pressure import DESC_TIRE_PRESSURE_LOW

VIN = "WBA00000000000001"
FRONT_LEFT = "vehicle.chassis.axle.row1.wheel.left.tire"
FRONT_RIGHT = "vehicle.chassis.axle.row1.wheel.right.tire"


class Car:
    """Both platforms, set up on a real coordinator."""

    def __init__(self, hass):
        self.hass = hass
        self.entry = MockConfigEntry(domain=DOMAIN, entry_id="entry")
        self.entry.add_to_hass(hass)
        self.coordinator = CardataCoordinator(hass=hass, entry_id="entry")
        self.coordinator.names[VIN] = "Car"
        self.registry = er.async_get(hass)
        hass.data[DOMAIN] = {"entry": SimpleNamespace(coordinator=self.coordinator, stream=None)}

    async def setup(self, monkeypatch):
        async def _no_wait(*args, **kwargs):
            return None

        monkeypatch.setattr(binary_module, "async_wait_for_bootstrap", _no_wait)
        # Its state comes from the stream manager, which is not part of this.
        monkeypatch.setattr(sensor_module, "CardataDiagnosticsSensor", lambda *args: None)
        for domain, module in (("sensor", sensor_module), ("binary_sensor", binary_module)):
            platform = MockEntityPlatform(
                self.hass, domain=domain, platform_name=DOMAIN, scan_interval=timedelta(minutes=1)
            )
            platform.config_entry = self.entry

            def add(entities, update=False, platform=platform):
                entities = [entity for entity in entities if entity is not None]
                self.hass.async_create_task(platform.async_add_entities(entities))

            await module.async_setup_entry(self.hass, self.entry, add)
        await self.hass.async_block_till_done()

    async def send(self, descriptor, value, unit="kPa"):
        self.coordinator.data.setdefault(VIN, {})[descriptor] = DescriptorState(value, unit, None)
        async_dispatcher_send(self.hass, self.coordinator.signal_update, VIN, descriptor)
        await self.hass.async_block_till_done()

    def state(self, domain, descriptor):
        entity_id = self.registry.async_get_entity_id(domain, DOMAIN, f"{VIN}_{descriptor}")
        return self.hass.states.get(entity_id) if entity_id else None

    def deviation(self, prefix):
        return self.state("sensor", f"{prefix}.pressureDeviation")

    @property
    def low(self):
        return self.state("binary_sensor", DESC_TIRE_PRESSURE_LOW)


@pytest.fixture
async def car(hass, monkeypatch):
    car = Car(hass)
    await car.setup(monkeypatch)
    return car


async def test_nothing_is_created_without_a_target(car):
    await car.send(f"{FRONT_LEFT}.pressure", 240)
    assert car.deviation(FRONT_LEFT) is None
    assert car.low is None


@pytest.mark.parametrize("order", [("pressure", "pressureTarget"), ("pressureTarget", "pressure")])
async def test_both_appear_whichever_reading_comes_first(car, order):
    values = {"pressure": 240, "pressureTarget": 250}
    for name in order:
        await car.send(f"{FRONT_LEFT}.{name}", values[name])
    assert float(car.deviation(FRONT_LEFT).state) == -10
    assert car.deviation(FRONT_LEFT).attributes["friendly_name"] == "Car Tire pressure deviation (front left)"
    assert car.deviation(FRONT_RIGHT) is None
    assert car.low.state == "off"


async def test_the_warning_lists_the_low_wheels_and_clears(car):
    for prefix in (FRONT_LEFT, FRONT_RIGHT):
        await car.send(f"{prefix}.pressureTarget", 250)
        await car.send(f"{prefix}.pressure", 250)
    # Exactly 10% below is still fine.
    await car.send(f"{FRONT_LEFT}.pressure", 225)
    assert car.low.state == "off"
    await car.send(f"{FRONT_LEFT}.pressure", 224)
    assert car.low.state == "on"
    assert car.low.attributes["low_tires"] == ["front_left"]
    await car.send(f"{FRONT_RIGHT}.pressure", 200)
    assert car.low.attributes["low_tires"] == ["front_left", "front_right"]
    for prefix in (FRONT_LEFT, FRONT_RIGHT):
        await car.send(f"{prefix}.pressure", 255)
    assert car.low.state == "off"
    assert car.low.attributes["low_tires"] == []


@pytest.mark.parametrize("value", [0, -1, None, "INVALID", True, float("nan")])
async def test_an_unusable_reading_changes_nothing(car, value):
    await car.send(f"{FRONT_LEFT}.pressureTarget", 250)
    await car.send(f"{FRONT_LEFT}.pressure", 200)
    await car.send(f"{FRONT_LEFT}.pressure", value)
    assert float(car.deviation(FRONT_LEFT).state) == -50
    assert car.low.state == "on"


async def test_a_pressure_above_target_is_no_warning(car):
    await car.send(f"{FRONT_LEFT}.pressureTarget", 250)
    await car.send(f"{FRONT_LEFT}.pressure", 300)
    assert float(car.deviation(FRONT_LEFT).state) == 50
    assert car.low.state == "off"


async def test_units_are_converted_before_comparing(car):
    await car.send(f"{FRONT_LEFT}.pressureTarget", 250)
    await car.send(f"{FRONT_LEFT}.pressure", 2.4, "bar")
    assert float(car.deviation(FRONT_LEFT).state) == -10


async def test_imperial_shows_psi(hass, monkeypatch):
    hass.config.units = US_CUSTOMARY_SYSTEM
    car = Car(hass)
    await car.setup(monkeypatch)
    await car.send(f"{FRONT_LEFT}.pressureTarget", 250)
    await car.send(f"{FRONT_LEFT}.pressure", 200)
    assert car.deviation(FRONT_LEFT).attributes["unit_of_measurement"] == "psi"
    assert float(car.deviation(FRONT_LEFT).state) == pytest.approx(-7.25, abs=0.01)


async def test_both_are_restored_before_the_first_poll(hass, monkeypatch):
    car = Car(hass)
    for domain, descriptor, object_id in (
        ("sensor", f"{FRONT_LEFT}.pressureDeviation", "deviation"),
        ("binary_sensor", DESC_TIRE_PRESSURE_LOW, "low"),
    ):
        car.registry.async_get_or_create(
            domain, DOMAIN, f"{VIN}_{descriptor}", suggested_object_id=object_id, config_entry=car.entry
        )
    entity_ids = {
        domain: car.registry.async_get_entity_id(domain, DOMAIN, f"{VIN}_{descriptor}")
        for domain, descriptor in (
            ("sensor", f"{FRONT_LEFT}.pressureDeviation"),
            ("binary_sensor", DESC_TIRE_PRESSURE_LOW),
        )
    }
    mock_restore_cache_with_extra_data(
        hass,
        [
            (State(entity_ids["sensor"], "-50.0"), {"native_value": -50.0, "native_unit_of_measurement": "kPa"}),
            (State(entity_ids["binary_sensor"], "on", {"low_tires": ["front_left"]}), {}),
        ],
    )
    await car.setup(monkeypatch)
    assert float(car.deviation(FRONT_LEFT).state) == -50
    assert car.low.state == "on"
    assert car.low.attributes["low_tires"] == ["front_left"]

    # Another wheel's reading says nothing about the one that was low.
    await car.send(f"{FRONT_RIGHT}.pressureTarget", 250)
    await car.send(f"{FRONT_RIGHT}.pressure", 250)
    assert car.low.state == "on"
    await car.send(f"{FRONT_LEFT}.pressureTarget", 250)
    await car.send(f"{FRONT_LEFT}.pressure", 250)
    assert car.low.state == "off"

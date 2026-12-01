"""Tests for the existing next-inspection timestamp sensor."""

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.core import State
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import EntityPlatform
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.cardata.const import DESC_INSPECTION_DATE, DOMAIN
from custom_components.cardata.coordinator import CardataCoordinator
from custom_components.cardata.descriptor_state import DescriptorState
from custom_components.cardata.sensor import CardataSensor, _parse_inspection_timestamp

VIN = "WBA00000000000001"
BMW_VALUE = "01.07.2029 00:00:00 UTC"
INSPECTION_TIME = datetime(2029, 7, 1, tzinfo=UTC)


@pytest.fixture
async def setup_platform(hass, entity_registry, device_registry):
    """Create HA entities with actual state restoration and a registry."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    platforms = []

    def coordinator():
        instance = CardataCoordinator(hass=hass, entry_id=entry.entry_id)
        instance.names[VIN] = "i4"
        return instance

    async def add(entities):
        platform = EntityPlatform(
            hass=hass,
            logger=logging.getLogger(__name__),
            domain="sensor",
            platform_name=DOMAIN,
            platform=None,
            scan_interval=timedelta(seconds=30),
            entity_namespace=None,
        )
        platform.config_entry = entry
        platform.async_prepare()
        platforms.append(platform)
        await platform.async_add_entities(entities)
        await hass.async_block_till_done()
        for entity in entities:
            assert entity.entity_id in platform.entities
        return platform

    yield entry, coordinator, add
    for platform in reversed(platforms):
        await platform.async_destroy()
    await hass.async_block_till_done()


def set_inspection(coordinator, value, unit=None):
    coordinator.data.setdefault(VIN, {})[DESC_INSPECTION_DATE] = DescriptorState(value=value, unit=unit, timestamp=None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (BMW_VALUE, INSPECTION_TIME),
        ("01.07.2029 00:00 UTC", INSPECTION_TIME),
        ("09/30/2018 23:00 UTC", datetime(2018, 9, 30, 23, tzinfo=UTC)),
    ],
)
def test_bmw_formats_are_utc_timestamps(value, expected):
    assert _parse_inspection_timestamp(value) == expected


async def test_existing_entity_keeps_identity_and_shows_timestamp(hass, setup_platform):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_inspection(coordinator, BMW_VALUE, "date")
    registry = er.async_get(hass)
    unique_id = f"{VIN}_{DESC_INSPECTION_DATE}"
    row = registry.async_get_or_create(
        "sensor", DOMAIN, unique_id, config_entry=entry, suggested_object_id="my_existing_inspection"
    )
    registry.async_update_entity(row.entity_id, name="Meine nächste Inspektion")
    sensor = CardataSensor(coordinator, VIN, DESC_INSPECTION_DATE)
    platform = await add([sensor])
    state = hass.states.get(row.entity_id)
    assert sensor.entity_id == row.entity_id
    assert registry.async_get(row.entity_id).unique_id == unique_id
    assert registry.async_get(row.entity_id).name == "Meine nächste Inspektion"
    assert sensor.device_class == SensorDeviceClass.TIMESTAMP
    assert state.state == INSPECTION_TIME.isoformat()
    assert "unit_of_measurement" not in state.attributes
    assert "state_class" not in state.attributes
    assert coordinator.get_state(VIN, DESC_INSPECTION_DATE).value == BMW_VALUE

    set_inspection(coordinator, "01.08.2029 00:00 UTC")
    sensor._handle_update(VIN, DESC_INSPECTION_DATE)
    assert hass.states.get(row.entity_id).state == "2029-08-01T00:00:00+00:00"
    await platform.async_reset()
    await hass.async_block_till_done()
    restored = CardataSensor(make_coordinator(), VIN, DESC_INSPECTION_DATE)
    await add([restored])
    assert restored.entity_id == row.entity_id
    assert registry.async_get(row.entity_id).name == "Meine nächste Inspektion"
    assert hass.states.get(row.entity_id).state == "2029-08-01T00:00:00+00:00"


@pytest.mark.parametrize("previous", [BMW_VALUE, "2029-07-01T00:00:00+00:00"])
async def test_old_and_new_states_restore(hass, setup_platform, previous):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    row = er.async_get(hass).async_get_or_create("sensor", DOMAIN, f"{VIN}_{DESC_INSPECTION_DATE}", config_entry=entry)
    sensor = CardataSensor(coordinator, VIN, DESC_INSPECTION_DATE)
    with patch.object(sensor, "async_get_last_state", new=AsyncMock(return_value=State(row.entity_id, previous))):
        await add([sensor])
    assert hass.states.get(row.entity_id).state == INSPECTION_TIME.isoformat()
    assert coordinator.get_state(VIN, DESC_INSPECTION_DATE).value == previous


async def test_native_restored_datetime_takes_precedence(hass, setup_platform):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    row = er.async_get(hass).async_get_or_create("sensor", DOMAIN, f"{VIN}_{DESC_INSPECTION_DATE}", config_entry=entry)
    sensor = CardataSensor(coordinator, VIN, DESC_INSPECTION_DATE)
    previous = State(row.entity_id, "01.01.2028 00:00 UTC")
    sensor_data = SimpleNamespace(native_value=INSPECTION_TIME, native_unit_of_measurement=None)
    with (
        patch.object(sensor, "async_get_last_state", new=AsyncMock(return_value=previous)),
        patch.object(sensor, "async_get_last_sensor_data", new=AsyncMock(return_value=sensor_data)),
    ):
        await add([sensor])
    assert hass.states.get(row.entity_id).state == INSPECTION_TIME.isoformat()


@pytest.mark.parametrize("invalid", ["2029-02-30", "2029-07-01T12:00:00", "invalid"])
async def test_invalid_values_are_unknown(hass, setup_platform, invalid):
    _, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_inspection(coordinator, invalid)
    sensor = CardataSensor(coordinator, VIN, DESC_INSPECTION_DATE)
    await add([sensor])
    assert sensor.native_value is None
    assert hass.states.get(sensor.entity_id).state == "unknown"


def test_utc_value_is_preserved_when_displayed_in_other_time_zones():
    timestamp = _parse_inspection_timestamp(BMW_VALUE)
    assert timestamp.astimezone(ZoneInfo("Europe/Berlin")).isoformat() == "2029-07-01T02:00:00+02:00"
    assert timestamp.astimezone(ZoneInfo("America/New_York")).isoformat() == "2029-06-30T20:00:00-04:00"

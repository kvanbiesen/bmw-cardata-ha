"""Tests for the existing last-trip sensor's timestamp presentation."""

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.core import State
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import EntityPlatform
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.cardata.const import DESC_TRIP_END_TIME, DOMAIN
from custom_components.cardata.coordinator import CardataCoordinator
from custom_components.cardata.descriptor_state import DescriptorState
from custom_components.cardata.sensor import CardataSensor

VIN = "WBA00000000000001"
EPOCH = 1795281746
TRIP_TIME = datetime(2026, 11, 21, 17, 22, 26, tzinfo=UTC)


@pytest.fixture
async def setup_platform(hass, entity_registry, device_registry):
    """Create real HA entities and restore-state/registry integration."""
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    hass.config.components.add(DOMAIN)
    hass.config.language = "en"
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
        await platform.platform_data.async_load_translations()
        await platform.async_add_entities(entities)
        await hass.async_block_till_done()
        for entity in entities:
            assert entity.entity_id in platform.entities
        return platform

    yield entry, coordinator, add
    for platform in reversed(platforms):
        await platform.async_destroy()
    await hass.async_block_till_done()


def set_trip(coordinator, value, unit=None):
    """Place an unmodified BMW reading in the coordinator."""
    coordinator.data.setdefault(VIN, {})[DESC_TRIP_END_TIME] = DescriptorState(
        value=value, unit=unit, timestamp="2026-11-21T17:22:25.999Z"
    )


@pytest.mark.parametrize(("raw", "unit", "custom_name"), [(EPOCH, None, None), (str(EPOCH), "s", "Meine letzte Fahrt")])
async def test_existing_entity_shows_timestamp_without_changing_identity(hass, setup_platform, raw, unit, custom_name):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_trip(coordinator, raw, unit)
    registry = er.async_get(hass)
    unique_id = f"{VIN}_{DESC_TRIP_END_TIME}"
    row = registry.async_get_or_create(
        "sensor", DOMAIN, unique_id, config_entry=entry, suggested_object_id="my_existing_trip_time"
    )
    registry.async_update_entity(row.entity_id, name=custom_name)

    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    await add([sensor])
    state = hass.states.get(row.entity_id)
    assert sensor.entity_id == row.entity_id
    assert registry.async_get(row.entity_id).unique_id == unique_id
    assert registry.async_get(row.entity_id).name == custom_name
    assert sensor.device_class == SensorDeviceClass.TIMESTAMP
    assert sensor.native_value == TRIP_TIME
    assert state.state == TRIP_TIME.isoformat()
    assert state.attributes["device_class"] == "timestamp"
    assert "unit_of_measurement" not in state.attributes
    assert "state_class" not in state.attributes
    assert state.attributes["friendly_name"] == (custom_name or "i4 Trip Last trip time")
    assert coordinator.get_state(VIN, DESC_TRIP_END_TIME).value == raw


@pytest.mark.parametrize("old_state", [str(EPOCH), "2026-11-21T18:22:26+01:00"])
async def test_old_and_new_saved_states_restore_as_timestamp(hass, setup_platform, old_state):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    registry = er.async_get(hass)
    row = registry.async_get_or_create("sensor", DOMAIN, f"{VIN}_{DESC_TRIP_END_TIME}", config_entry=entry)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    previous = State(row.entity_id, old_state, {"timestamp": "2026-11-20T10:00:00+00:00"})
    with patch.object(sensor, "async_get_last_state", new=AsyncMock(return_value=previous)):
        await add([sensor])
    assert hass.states.get(row.entity_id).state == TRIP_TIME.isoformat()
    assert sensor.native_value == TRIP_TIME
    assert coordinator.get_state(VIN, DESC_TRIP_END_TIME).value == EPOCH


async def test_restored_native_sensor_data_takes_precedence(hass, setup_platform):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    row = er.async_get(hass).async_get_or_create("sensor", DOMAIN, f"{VIN}_{DESC_TRIP_END_TIME}", config_entry=entry)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    previous = State(row.entity_id, "100", {"unit_of_measurement": "s"})
    sensor_data = SimpleNamespace(native_value=TRIP_TIME, native_unit_of_measurement=None)
    with (
        patch.object(sensor, "async_get_last_state", new=AsyncMock(return_value=previous)),
        patch.object(sensor, "async_get_last_sensor_data", new=AsyncMock(return_value=sensor_data)),
    ):
        await add([sensor])
    assert hass.states.get(row.entity_id).state == TRIP_TIME.isoformat()
    assert coordinator.get_state(VIN, DESC_TRIP_END_TIME).value == EPOCH


@pytest.mark.parametrize("invalid", ["NaN", "2026-11-21T17:22:26"])
async def test_invalid_restored_values_do_not_become_a_date(hass, setup_platform, invalid):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    row = er.async_get(hass).async_get_or_create("sensor", DOMAIN, f"{VIN}_{DESC_TRIP_END_TIME}", config_entry=entry)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    with patch.object(sensor, "async_get_last_state", new=AsyncMock(return_value=State(row.entity_id, invalid))):
        await add([sensor])
    assert sensor.native_value is None
    assert hass.states.get(row.entity_id).state == "unknown"
    assert coordinator.get_state(VIN, DESC_TRIP_END_TIME) is None


@pytest.mark.parametrize("invalid", [True, "NaN", 10**30])
async def test_invalid_bmw_values_are_not_shown_as_dates(hass, setup_platform, invalid):
    _, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_trip(coordinator, invalid)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    await add([sensor])
    assert sensor.native_value is None
    assert hass.states.get(sensor.entity_id).state == "unknown"


async def test_changed_reading_updates_the_same_entity(hass, setup_platform):
    _, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_trip(coordinator, EPOCH)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    await add([sensor])
    entity_id = sensor.entity_id
    with patch.object(sensor, "async_write_ha_state", wraps=sensor.async_write_ha_state) as write:
        sensor._handle_update(VIN, DESC_TRIP_END_TIME)
        write.assert_not_called()
        set_trip(coordinator, EPOCH + 60)
        sensor._handle_update(VIN, DESC_TRIP_END_TIME)
        write.assert_called_once()
    assert sensor.entity_id == entity_id
    assert hass.states.get(entity_id).state == (TRIP_TIME + timedelta(seconds=60)).isoformat()
    assert coordinator.get_state(VIN, DESC_TRIP_END_TIME).value == EPOCH + 60


async def test_reload_restores_timestamp_and_custom_name(hass, setup_platform):
    entry, make_coordinator, add = setup_platform
    coordinator = make_coordinator()
    set_trip(coordinator, EPOCH)
    sensor = CardataSensor(coordinator, VIN, DESC_TRIP_END_TIME)
    registry = er.async_get(hass)
    row = registry.async_get_or_create(
        "sensor", DOMAIN, sensor.unique_id, config_entry=entry, suggested_object_id="my_existing_trip_time"
    )
    registry.async_update_entity(row.entity_id, name="Meine letzte Fahrt")
    platform = await add([sensor])
    await platform.async_reset()
    await hass.async_block_till_done()

    new_coordinator = make_coordinator()
    restored = CardataSensor(new_coordinator, VIN, DESC_TRIP_END_TIME)
    await add([restored])
    assert restored.entity_id == row.entity_id
    assert registry.async_get(row.entity_id).name == "Meine letzte Fahrt"
    assert hass.states.get(row.entity_id).state == TRIP_TIME.isoformat()
    assert new_coordinator.get_state(VIN, DESC_TRIP_END_TIME).value == EPOCH

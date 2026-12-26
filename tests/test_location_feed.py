# Copyright (c) 2025, Renaud Allard <renaud@allard.it>, Kris Van Biesen <kvanbiesen@gmail.com>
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

"""Tests for the GPS feed that motion detection runs on."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import State
from pytest_homeassistant.common import (
    MockConfigEntry,
    MockEntityPlatform,
    mock_restore_cache_with_extra_data,
)

from custom_components.cardata import binary_sensor as binary_sensor_platform, telematics
from custom_components.cardata.const import (
    DESC_TRAVELLED_DISTANCE,
    DOMAIN,
    LOCATION_LATITUDE_DESCRIPTOR,
    LOCATION_LONGITUDE_DESCRIPTOR,
)
from custom_components.cardata.coordinator import CardataCoordinator
from custom_components.cardata.coordinator_housekeeping import async_cleanup_old_descriptors
from custom_components.cardata.device_tracker import CardataDeviceTracker
from custom_components.cardata.geo_utils import coordinates_paired, is_older_fix
from custom_components.cardata.http_retry import HttpResponse

VIN = "WBA00000000000001"


@pytest.fixture
def coordinator():
    with (
        patch("custom_components.cardata.coordinator.async_dispatcher_send"),
        patch("custom_components.cardata.coordinator.async_call_later"),
    ):
        yield CardataCoordinator(MagicMock(), "entry")


def _send(coordinator, descriptor, value, timestamp):
    message = {"vin": VIN, "data": {descriptor: {"value": value, "timestamp": timestamp}}}
    asyncio.run(coordinator.async_handle_message(message))


def test_a_fix_reaches_the_motion_detector_without_a_device_tracker(coordinator):
    """Home Assistant never adds a disabled tracker, so the coordinator must feed it."""
    _send(coordinator, LOCATION_LATITUDE_DESCRIPTOR, 52.52, "2026-11-21T08:00:00Z")
    assert VIN not in coordinator._motion_detector.get_tracked_vins()

    _send(coordinator, LOCATION_LONGITUDE_DESCRIPTOR, 13.405, "2026-11-21T08:00:00Z")

    assert VIN in coordinator._motion_detector.get_tracked_vins()


def _fix(lat, lon, timestamp):
    """Return a whole fix the way BMW's API writes it, with the values as text."""
    data = {
        LOCATION_LATITUDE_DESCRIPTOR: {"value": str(lat), "timestamp": timestamp},
        LOCATION_LONGITUDE_DESCRIPTOR: {"value": str(lon), "timestamp": timestamp},
    }
    return {"vin": VIN, "data": data}


def test_a_polled_position_is_not_movement(coordinator):
    """A car polled 15 km from its last position is parked there for all we know."""
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z")))
    asyncio.run(coordinator.async_handle_message(_fix(52.40, 13.30, "2026-11-21T09:00:00Z"), is_telematic=True))

    assert coordinator.data[VIN][LOCATION_LATITUDE_DESCRIPTOR].value == "52.4"
    assert coordinator.get_derived_is_moving(VIN) is False


def test_a_car_streamed_where_a_poll_found_it_has_not_moved(coordinator):
    """The stream can miss the end of a trip that the trip-end poll then brings."""
    asyncio.run(coordinator.async_handle_message(_fix(52.50, 13.38, "2026-11-21T08:00:00Z")))
    asyncio.run(coordinator.async_handle_message(_fix(52.49, 13.37, "2026-11-21T08:05:00Z"), is_telematic=True))
    asyncio.run(coordinator.async_handle_message(_fix(52.49, 13.37, "2026-11-21T13:00:00Z")))

    assert coordinator.get_derived_is_moving(VIN) is False


def test_an_older_polled_position_does_not_replace_the_streamed_one(coordinator):
    asyncio.run(coordinator.async_handle_message(_fix(52.40, 13.30, "2026-11-21T09:00:00Z")))
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z"), is_telematic=True))

    assert coordinator.data[VIN][LOCATION_LATITUDE_DESCRIPTOR].value == "52.4"
    assert coordinator.data[VIN][LOCATION_LONGITUDE_DESCRIPTOR].value == "13.3"


def test_a_position_held_over_an_older_polled_one_is_not_evicted(coordinator):
    asyncio.run(coordinator.async_handle_message(_fix(52.40, 13.30, "2026-11-21T09:00:00Z")))
    for descriptor in (LOCATION_LATITUDE_DESCRIPTOR, LOCATION_LONGITUDE_DESCRIPTOR):
        coordinator.data[VIN][descriptor].last_seen -= coordinator._MAX_DESCRIPTOR_AGE_SECONDS + 1
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z"), is_telematic=True))
    asyncio.run(async_cleanup_old_descriptors(coordinator))

    assert coordinator.data[VIN][LOCATION_LATITUDE_DESCRIPTOR].value == "52.4"


def test_a_newer_polled_position_is_taken(coordinator):
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z")))
    asyncio.run(coordinator.async_handle_message(_fix(52.40, 13.30, "2026-11-21T09:00:00Z"), is_telematic=True))

    assert coordinator.data[VIN][LOCATION_LATITUDE_DESCRIPTOR].value == "52.4"


@pytest.mark.parametrize(
    ("timestamp", "stored", "older"),
    [
        ("2026-11-21T08:00:00Z", "2026-11-21T09:00:00Z", True),
        ("2026-11-21T08:00:00.000Z", "2026-11-21T09:30:00+02:00", False),
        ("2026-11-21T09:00:00Z", "2026-11-21T09:00:00Z", False),
        (None, "2026-11-21T09:00:00Z", False),
        ("2026-11-21T08:00:00Z", None, False),
        ("yesterday", "2026-11-21T09:00:00Z", False),
        ("2026-11-21T08:00:00", "2026-11-21T09:00:00Z", False),
        ("2026-11-21T08:00:00Z", "2999-11-21T09:00:00Z", False),
    ],
)
def test_only_a_timestamp_that_compares_makes_a_reading_older(timestamp, stored, older):
    assert is_older_fix(timestamp, stored) is older


def test_a_streamed_position_still_is_movement(coordinator):
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z")))
    asyncio.run(coordinator.async_handle_message(_fix(52.40, 13.30, "2026-11-21T09:00:00Z")))

    assert coordinator.get_derived_is_moving(VIN) is True


@pytest.mark.parametrize(("polled", "moving"), [(True, False), (False, True)])
def test_only_a_streamed_odometer_is_movement(coordinator, freezer, polled, moving):
    """Without GPS a rising odometer means driving, but not when a poll finds it hours later."""

    def odometer(value):
        return {"vin": VIN, "data": {DESC_TRAVELLED_DISTANCE: {"value": value, "unit": "km"}}}

    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z")))
    asyncio.run(coordinator.async_handle_message(odometer(1000.0)))
    freezer.tick(1800)
    assert coordinator.get_derived_is_moving(VIN) is False
    freezer.tick(1800)
    asyncio.run(coordinator.async_handle_message(odometer(1015.0), is_telematic=polled))
    assert coordinator.get_derived_is_moving(VIN) is moving

    freezer.tick(1800)
    asyncio.run(coordinator.async_handle_message(odometer(1016.0)))
    assert coordinator.get_derived_is_moving(VIN) is True


def test_null_island_is_not_fed(coordinator):
    _send(coordinator, LOCATION_LATITUDE_DESCRIPTOR, 0.0, "2026-11-21T08:00:00Z")
    _send(coordinator, LOCATION_LONGITUDE_DESCRIPTOR, 0.0, "2026-11-21T08:00:00Z")

    assert VIN not in coordinator._motion_detector.get_tracked_vins()


def test_a_trip_shows_on_the_odometer_when_only_polls_bring_a_position(coordinator, freezer):
    runtime = MagicMock()
    coordinator.hass.data = {DOMAIN: {"entry": runtime}}
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z"), is_telematic=True))
    seen = []
    for kilometres in [1000, *range(1000, 1010), *[1009] * 20]:
        freezer.tick(60)
        odometer = {"vehicle.vehicle.travelledDistance": {"value": kilometres, "unit": "km"}}
        asyncio.run(coordinator.async_handle_message({"vin": VIN, "data": odometer}))
        asyncio.run(coordinator._async_log_diagnostics())
        seen.append(coordinator._last_derived_is_moving.get(VIN))

    assert seen[0] is False and True in seen and seen[-1] is False
    runtime.request_trip_poll.assert_called_once_with(VIN)


def test_the_first_streamed_position_away_from_a_polled_one_is_movement(coordinator):
    asyncio.run(coordinator.async_handle_message(_fix(52.52, 13.405, "2026-11-21T08:00:00Z"), is_telematic=True))
    assert coordinator.get_derived_is_moving(VIN) is False
    asyncio.run(coordinator.async_handle_message(_fix(52.53, 13.405, "2026-11-21T09:00:00Z")))

    assert coordinator.get_derived_is_moving(VIN) is True


def test_halves_with_matching_timestamps_pair():
    assert coordinates_paired("2026-11-21T08:00:00Z", "2026-11-21T08:00:02Z", 0.0, 100.0)[0]


def test_halves_without_timestamps_pair_on_arrival():
    assert coordinates_paired(None, None, 100.0, 110.0)[0]
    assert not coordinates_paired(None, None, 100.0, 140.0)[0]


def test_halves_of_two_fixes_do_not_pair_however_close_they_arrive():
    """The first half of the next fix lands while its other half is still on the way."""
    assert not coordinates_paired("2026-11-21T08:00:00Z", "2026-11-21T08:00:20Z", 100.0, 117.6)[0]


def test_a_new_half_is_not_fed_with_the_previous_fix(coordinator):
    _send(coordinator, LOCATION_LATITUDE_DESCRIPTOR, 52.52, "2026-11-21T08:00:00Z")
    _send(coordinator, LOCATION_LONGITUDE_DESCRIPTOR, 13.405, "2026-11-21T08:00:00Z")
    with patch.object(coordinator, "_update_location_tracking") as feed:
        _send(coordinator, LOCATION_LATITUDE_DESCRIPTOR, 52.53, "2026-11-21T08:00:20Z")
        feed.assert_not_called()
        _send(coordinator, LOCATION_LONGITUDE_DESCRIPTOR, 13.41, "2026-11-21T08:00:20Z")
        feed.assert_called_once_with(VIN, 52.53, 13.41)


@patch("custom_components.cardata.coordinator.async_call_later")
async def test_a_fix_seen_before_the_platform_loads_still_gets_its_is_moving_sensor(_call_later, hass):
    """The bootstrap seed or an early stream message can bring the first fix before the platform listens."""
    entry = MockConfigEntry(domain=DOMAIN, data={"allowed_vins": [VIN]})
    entry.add_to_hass(hass)
    coordinator = CardataCoordinator(hass, entry.entry_id)
    coordinator._allowed_vins = {VIN}
    coordinator._allowed_vins_initialized = True
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = SimpleNamespace(coordinator=coordinator, stream=MagicMock())
    fix = {
        LOCATION_LATITUDE_DESCRIPTOR: {"value": 52.5, "timestamp": "2026-11-21T08:00:00Z"},
        LOCATION_LONGITUDE_DESCRIPTOR: {"value": 13.4, "timestamp": "2026-11-21T08:00:00Z"},
    }
    await coordinator.async_handle_message({"vin": VIN, "data": fix}, is_telematic=True)
    added = []

    def add_entities(entities, *_args):
        added.extend(entity for entity in entities if getattr(entity, "descriptor", None) == "vehicle.isMoving")

    with patch("custom_components.cardata.binary_sensor.async_wait_for_bootstrap"):
        await binary_sensor_platform.async_setup_entry(hass, entry, add_entities)
    await hass.async_block_till_done()

    assert len(added) == 1
    await coordinator.async_stop_watchdog()


def test_a_poll_does_not_log_the_position(caplog):
    data = _fix(52.4012, -13.3034, "2026-11-21T09:00:00Z")["data"]
    data["vehicle.drivetrain.batteryManagement.header"] = {"value": "80"}
    text = json.dumps({"telematicData": data})
    entry = SimpleNamespace(entry_id="entry", data={"access_token": "token", "hv_container_id": "hv-1"})
    runtime = MagicMock()
    runtime.coordinator.async_handle_message = AsyncMock()
    caplog.set_level(logging.DEBUG, logger="custom_components.cardata")
    with (
        patch("custom_components.cardata.auth.async_ensure_valid_token", AsyncMock(return_value=True)),
        patch.object(
            telematics,
            "async_request_with_retry",
            AsyncMock(return_value=(HttpResponse(status=200, text=text, headers={}), None)),
        ),
        patch.object(telematics, "async_store_poll_times", AsyncMock()),
        patch.object(telematics, "async_dispatcher_send"),
    ):
        result = asyncio.run(telematics.async_perform_telematic_fetch(MagicMock(), entry, runtime, vin_override=VIN))

    assert result.status is True
    message = runtime.coordinator.async_handle_message.await_args.args[0]
    assert message["data"][LOCATION_LATITUDE_DESCRIPTOR]["value"] == "52.4012"
    assert "Cardata telematic data for" in caplog.text
    assert "52.4012" not in caplog.text and "13.3034" not in caplog.text
    assert VIN not in caplog.text
    assert "vehicle.drivetrain.batteryManagement.header" in caplog.text


@pytest.mark.parametrize(
    ("stored", "polled_at", "latitude"),
    [
        ({"fix_timestamp": "2026-11-21T09:00:00Z"}, "2026-11-21T08:00:00Z", 52.40),
        ({"fix_timestamp": "2026-11-21T09:00:00Z"}, "2026-11-21T10:00:00Z", 52.52),
        ({"fix_timestamp": None}, "2026-11-21T08:00:00Z", 52.52),
        ({"fix_timestamp": 5}, "2026-11-21T08:00:00Z", 52.52),
        ({}, "2026-11-21T08:00:00Z", 52.52),
    ],
)
async def test_a_restored_position_gives_way_only_to_a_later_one(hass, stored, polled_at, latitude):
    state = State("device_tracker.car", "not_home", {"latitude": 52.40, "longitude": 13.30})
    mock_restore_cache_with_extra_data(hass, [(state, stored)])
    coordinator = CardataCoordinator(hass, "entry")
    coordinator.names[VIN] = "Car"
    tracker = CardataDeviceTracker(coordinator, VIN)
    tracker.entity_id = "device_tracker.car"
    await MockEntityPlatform(hass, domain="device_tracker", platform_name=DOMAIN).async_add_entities([tracker])
    assert tracker.latitude == 52.40

    await coordinator.async_handle_message(_fix(52.52, 13.405, polled_at), is_telematic=True)
    await hass.async_block_till_done()

    assert tracker.latitude == latitude
    kept = polled_at if latitude == 52.52 else stored["fix_timestamp"]
    assert tracker.extra_restore_state_data.as_dict() == {"fix_timestamp": kept}
    await coordinator.async_stop_watchdog()

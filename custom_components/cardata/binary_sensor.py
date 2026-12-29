# Copyright (c) 2025, Renaud Allard <renaud@allard.it>, Kris Van Biesen <kvanbiesen@gmail.com>, Jyri Saukkonen <jyri.saukkonen+jjyksi@gmail.com>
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

"""Binary sensor platform for BMW CarData."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, State, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_registry import (
    async_entries_for_config_entry,
    async_get,
)
from homeassistant.helpers.restore_state import RestoreEntity

from .condition_based_services import DESC_CBS_SERVICE_DUE
from .const import DOMAIN, OPENING_STATUS_DESCRIPTORS, OPENING_UNIQUE_ID_SUFFIX
from .coordinator import CardataCoordinator
from .entity import CardataEntity, forget_removed_vehicles
from .runtime import CardataRuntimeData
from .tire_pressure import (
    DESC_TIRE_PRESSURE_LOW,
    TIRE_DEVIATION_DESCRIPTORS,
    TIRE_SOURCE_DESCRIPTORS,
    CardataTirePressureLowSensor,
    read_wheel,
)
from .utils import async_wait_for_bootstrap

_LOGGER = logging.getLogger(__name__)

DOOR_NON_DOOR_DESCRIPTORS = (
    "vehicle.body.trunk.isOpen",
    "vehicle.body.hood.isOpen",
    "vehicle.body.trunk.door.isOpen",
    "vehicle.body.trunk.left.door.isOpen",
    "vehicle.body.trunk.lower.door.isOpen",
    "vehicle.body.trunk.right.door.isOpen",
    "vehicle.body.trunk.upper.door.isOpen",
)

DOOR_DESCRIPTORS = (
    "vehicle.cabin.door.row1.driver.isOpen",
    "vehicle.cabin.door.row1.passenger.isOpen",
    "vehicle.cabin.door.row2.driver.isOpen",
    "vehicle.cabin.door.row2.passenger.isOpen",
)

WINDOW_BOOL_DESCRIPTORS = ("vehicle.body.trunk.window.isOpen",)

MOTION_DESCRIPTORS = ("vehicle.isMoving",)

# The string sensor keeps the catalogue title, so the binary sensor needs its own.
OPENING_STATUS_TITLES = {
    "vehicle.cabin.window.row1.driver.status": "Window open (front driver)",
    "vehicle.cabin.window.row1.passenger.status": "Window open (front passenger)",
    "vehicle.cabin.window.row2.driver.status": "Window open (rear driver)",
    "vehicle.cabin.window.row2.passenger.status": "Window open (rear passenger)",
    "vehicle.cabin.sunroof.status": "Sunroof open",
}


OPENING_CLOSED_VALUES = frozenset({"CLOSED"})
OPENING_OPEN_VALUES = frozenset({"OPEN", "INTERMEDIATE"})

# BMW types the tailgate window as a boolean but documents the same value range
# as the windows, so it can turn up in either form.
OPENING_VALUE_DESCRIPTORS = frozenset(OPENING_STATUS_DESCRIPTORS) | frozenset(WINDOW_BOOL_DESCRIPTORS)


def opening_status_to_bool(value: object) -> bool | None:
    """Map a BMW opening enum string onto a binary sensor state.

    BMW documents CLOSED, INTERMEDIATE, OPEN and INVALID for these
    descriptors. INVALID and anything unrecognised return None, which the
    sensor shows as unknown rather than as a guess at open or closed.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    if normalized in OPENING_CLOSED_VALUES:
        return False
    if normalized in OPENING_OPEN_VALUES:
        return True
    return None


def coerce_binary_value(descriptor: str, value: object) -> bool | None:
    """Return the boolean a binary sensor must show, or None if unusable."""
    if isinstance(value, bool):
        return value
    if descriptor in OPENING_VALUE_DESCRIPTORS:
        return opening_status_to_bool(value)
    return None


def descriptor_from_unique_id(unique_id_tail: str) -> str:
    """Return the descriptor the tail of a binary sensor unique_id refers to."""
    candidate = unique_id_tail.removesuffix(OPENING_UNIQUE_ID_SUFFIX)
    if candidate in OPENING_STATUS_DESCRIPTORS:
        return candidate
    return unique_id_tail


class CardataBinarySensor(CardataEntity, RestoreEntity, BinarySensorEntity):
    """Binary sensor for boolean telematic data."""

    _attr_should_poll = False
    _attr_is_on: bool | None = None

    def __init__(self, coordinator: CardataCoordinator, vin: str, descriptor: str) -> None:
        super().__init__(coordinator, vin, descriptor)
        self._unsubscribe: Callable[[], None] | None = None
        self._published_attributes: dict[str, Any] | None = None

        if descriptor in DOOR_NON_DOOR_DESCRIPTORS or descriptor in DOOR_DESCRIPTORS:
            self._attr_device_class = BinarySensorDeviceClass.DOOR
        elif descriptor in MOTION_DESCRIPTORS:
            self._attr_device_class = BinarySensorDeviceClass.MOVING
        elif descriptor in WINDOW_BOOL_DESCRIPTORS:
            self._attr_device_class = BinarySensorDeviceClass.WINDOW
        elif descriptor == DESC_CBS_SERVICE_DUE:
            self._attr_device_class = BinarySensorDeviceClass.PROBLEM
        elif descriptor in OPENING_STATUS_DESCRIPTORS:
            # The sunroof is a window too: Home Assistant has no trigger
            # integration for the opening device class.
            self._attr_device_class = BinarySensorDeviceClass.WINDOW
            self._attr_unique_id = f"{vin}_{descriptor}{OPENING_UNIQUE_ID_SUFFIX}"

    def _format_name(self) -> str:
        """Prefer the binary-specific title for derived opening sensors."""
        title = OPENING_STATUS_TITLES.get(self._descriptor)
        if title:
            return title
        return super()._format_name()

    async def async_added_to_hass(self) -> None:
        """Restore state and subscribe to updates."""
        await super().async_added_to_hass()

        # Re-signal entity existence for virtual sensors (critical after restart)
        # Without this, coordinator won't schedule updates for derived motion state
        if self._descriptor == "vehicle.isMoving":
            self._coordinator._motion_detector.signal_entity_created(self._vin)

        # Track if we restored state (to ensure fresh data updates it)
        restored_state = False

        if getattr(self, "_attr_is_on", None) is None:
            last_state = await self.async_get_last_state()
            if last_state and last_state.state not in ("unknown", "unavailable"):
                # Special handling for vehicle.isMoving: don't restore state
                # The motion detector loses GPS history on restart, so restored
                # "moving" state would be stale. Let the coordinator provide fresh state.
                if self.descriptor == "vehicle.isMoving":
                    # Start with False (not moving) as safe default
                    self._attr_is_on = False
                else:
                    self._attr_is_on = last_state.state.lower() == "on"
                    restored_state = True
                    if self.descriptor == DESC_CBS_SERVICE_DUE:
                        await self._async_restore_due_items(last_state)

        self._unsubscribe = async_dispatcher_connect(
            self.hass,
            self._coordinator.signal_update,
            self._handle_update,
        )

        # Get initial value from coordinator (may have arrived before we subscribed)
        # If we restored state, check for fresh data to ensure we're not stuck with old value
        if restored_state:
            state = self._coordinator.get_state(self.vin, self.descriptor)
            fresh_value = coerce_binary_value(self.descriptor, state.value) if state else None
            if fresh_value is not None:
                # Fresh data available - use it (may differ from restored value)
                if self._attr_is_on != fresh_value:
                    self._attr_is_on = fresh_value
                    self.schedule_update_ha_state()

        # Always do initial update to get current state from coordinator
        # For isMoving: this gets the derived motion state from GPS tracking
        # For other sensors: this ensures we have the latest MQTT data
        self._handle_update(self.vin, self.descriptor)

    async def _async_restore_due_items(self, last_state: State) -> None:
        """Bring back the list of due items with the service due flag.

        It lives in an attribute read from the coordinator, and only the
        daily service schedule read refills it, up to a day after a restart.
        """
        if self._coordinator.get_state(self.vin, self.descriptor) is not None:
            return
        due_items = last_state.attributes.get("due_items")
        await self._coordinator.async_restore_descriptor_state(
            self.vin,
            self.descriptor,
            self._attr_is_on,
            None,
            last_state.attributes.get("timestamp"),
            {"due_items": list(due_items)} if isinstance(due_items, list) else None,
        )

    async def async_will_remove_from_hass(self) -> None:
        """Unsubscribe from updates."""
        await super().async_will_remove_from_hass()
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None

    @callback
    def _handle_update(self, vin: str, descriptor: str) -> None:
        """Handle incoming data updates from coordinator.

        SMART FILTERING: Only updates Home Assistant if the binary sensor's
        state actually changed. This prevents HA spam while ensuring sensors
        restore from 'unknown' state after reload.
        """
        if vin != self.vin or descriptor != self.descriptor:
            return

        # Ghost cars (e.g. family sharing with limited access) are handled by
        # async_cleanup_ghost_devices(), which removes the whole device after
        # a grace period. Gating value display here on the *current* total
        # descriptor count would permanently freeze legitimate low-descriptor
        # vehicles at "unknown" once this handler's own descriptor stops
        # updating, since it's never re-invoked just because some other
        # descriptor later pushes the count over the threshold.
        state = self._coordinator.get_state(vin, descriptor)
        if not state:
            return

        new_value = coerce_binary_value(descriptor, state.value)
        if new_value is None and descriptor not in OPENING_VALUE_DESCRIPTORS:
            # A value that is neither a boolean nor an opening enum belongs to
            # the sensor platform, so leave this entity as it is.
            return

        # SMART FILTERING: Check if sensor's current state differs from new value
        current_value = getattr(self, "_attr_is_on", None)

        # The service due flag can stay on while the list of due items changes.
        attributes_changed = state.attributes is not None and state.attributes != self._published_attributes

        # Only update HA if state actually changed or sensor is unknown
        if current_value == new_value and not attributes_changed:
            # Binary sensor already has this state - skip HA update!
            # Example: Door lock stays "locked" for hours
            # - Coordinator sends "locked" every 5 seconds
            # - Binary sensor: "I'm already 'locked' → SKIP"
            # - Result: No HA spam! [OK]
            return

        # State changed or sensor is unknown - update it!
        self._attr_is_on = new_value
        self._published_attributes = state.attributes
        self.async_write_ha_state()

    @property
    def icon(self) -> str | None:
        """Return dynamic icon based on state."""
        # Door sensors - dynamic icon based on state
        if self.descriptor and self.descriptor in DOOR_DESCRIPTORS:
            return "mdi:car-door"

        # Door non Door sensors - dynamic icon based on state
        if self.descriptor and self.descriptor in DOOR_NON_DOOR_DESCRIPTORS:
            is_open = getattr(self, "_attr_is_on", False)
            if is_open:
                return "mdi:circle-outline"
            else:
                return "mdi:circle"

        # Motion sensors - dynamic icon based on state
        if self.descriptor and self.descriptor in MOTION_DESCRIPTORS:
            is_moving = getattr(self, "_attr_is_on", False)
            if is_moving:
                return "mdi:car-arrow-right"
            else:
                return "mdi:car-brake-parking"

        # Return existing icon attribute if set
        return getattr(self, "_attr_icon", None)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry, async_add_entities) -> None:
    """Set up binary sensors for a config entry."""
    runtime: CardataRuntimeData = hass.data[DOMAIN][entry.entry_id]
    coordinator: CardataCoordinator = runtime.coordinator
    stream_manager = runtime.stream

    # Wait for bootstrap to finish so VIN → name mapping exists.
    await async_wait_for_bootstrap(stream_manager, context="Binary sensor setup")

    entities: dict[tuple[str, str], CardataBinarySensor] = {}
    tire_pressure_entities: dict[str, CardataTirePressureLowSensor] = {}
    forget_removed_vehicles(hass, entry, entities, tire_pressure_entities)

    def ensure_tire_pressure_sensor(vin: str, *, restored: bool = False) -> None:
        """Ensure the low pressure sensor exists once one wheel has a pressure and a target."""
        if vin in tire_pressure_entities:
            return
        if not restored and all(
            read_wheel(coordinator, vin, wheel) is None for wheel in TIRE_DEVIATION_DESCRIPTORS.values()
        ):
            return
        tire_pressure_entities[vin] = CardataTirePressureLowSensor(coordinator, vin)
        async_add_entities([tire_pressure_entities[vin]])

    def ensure_entity(vin: str, descriptor: str, *, assume_binary: bool = False, from_signal: bool = False) -> None:
        """Ensure binary sensor entity exists for VIN + descriptor.

        Args:
            vin: Vehicle identification number.
            descriptor: The telematic descriptor (e.g., "vehicle.cabin.door.row1.driver.isOpen").
            assume_binary: If True, create entity even without coordinator state.
                Used when restoring entities from entity registry.
            from_signal: If True, trust the signal and create entity even without
                coordinator state. Used when called from dispatcher signals.
        """
        if (vin, descriptor) in entities:
            return

        state = coordinator.get_state(vin, descriptor)
        if state:
            # Opening descriptors are known upfront and never carry a boolean.
            if descriptor not in OPENING_STATUS_DESCRIPTORS and not isinstance(state.value, bool):
                return
        elif not assume_binary and not from_signal:
            return

        entity = CardataBinarySensor(coordinator, vin, descriptor)
        entities[(vin, descriptor)] = entity
        async_add_entities([entity])

        # Re-populate tracking set for derived isMoving sensor so coordinator knows it exists
        # This is critical after restart when tracking set is empty but entity is restored
        if descriptor == "vehicle.isMoving":
            coordinator._motion_detector.signal_entity_created(vin)

    # Subscribe to signals FIRST to catch any descriptors arriving during setup
    # This prevents race conditions where descriptors arrive between iter_descriptors
    # and signal subscription
    async def async_handle_new_binary_sensor(vin: str, descriptor: str) -> None:
        ensure_entity(vin, descriptor, from_signal=True)

    entry.async_on_unload(async_dispatcher_connect(hass, coordinator.signal_new_binary, async_handle_new_binary_sensor))

    # Opening descriptors carry a string, so they announce themselves on the
    # sensor signal rather than the binary one.
    async def async_handle_new_opening_sensor(vin: str, descriptor: str) -> None:
        if descriptor in OPENING_STATUS_DESCRIPTORS:
            ensure_entity(vin, descriptor, from_signal=True)

    entry.async_on_unload(
        async_dispatcher_connect(hass, coordinator.signal_new_sensor, async_handle_new_opening_sensor)
    )

    # The low pressure sensor needs a pressure and its target, which can arrive
    # apart, so it follows every update of either.
    @callback
    def async_handle_tire_update(vin: str, descriptor: str) -> None:
        if descriptor in TIRE_SOURCE_DESCRIPTORS:
            ensure_tire_pressure_sensor(vin)

    for signal in (coordinator.signal_new_sensor, coordinator.signal_update):
        entry.async_on_unload(async_dispatcher_connect(hass, signal, async_handle_tire_update))

    # Note: Apart from that, we don't subscribe to signal_update for entity creation here.
    # - signal_new_binary handles new boolean descriptors
    # - iter_descriptors() loop below handles existing data
    # - Individual entities subscribe to signal_update for their own state updates
    # This avoids duplicate processing on every update.

    # Restore enabled binary sensors from entity registry
    entity_registry = async_get(hass)

    for entity_entry in async_entries_for_config_entry(entity_registry, entry.entry_id):
        if entity_entry.domain not in ("binary_sensor", "sensor") or entity_entry.disabled_by is not None:
            continue

        unique_id = entity_entry.unique_id
        if not unique_id or "_" not in unique_id:
            continue

        vin, descriptor = unique_id.split("_", 1)

        if entity_entry.domain == "sensor":
            # An install that predates these binary sensors has no binary_sensor
            # entry to restore from, and coordinator.data is still empty this
            # early on a reload, so the string sensor is the only trace an
            # opening descriptor leaves behind.
            if descriptor in OPENING_STATUS_DESCRIPTORS:
                ensure_entity(vin, descriptor, assume_binary=True)
            continue

        if descriptor == DESC_TIRE_PRESSURE_LOW:
            ensure_tire_pressure_sensor(vin, restored=True)
            continue

        ensure_entity(vin, descriptor_from_unique_id(descriptor), assume_binary=True)

    # Add binary sensors from coordinator state
    for vin, descriptor in coordinator.iter_descriptors(binary=True):
        ensure_entity(vin, descriptor)

    # Add the derived opening sensors, whose source values are strings
    for vin, descriptor in coordinator.iter_descriptors(binary=False):
        if descriptor in OPENING_STATUS_DESCRIPTORS:
            ensure_entity(vin, descriptor)
        if descriptor in TIRE_SOURCE_DESCRIPTORS:
            ensure_tire_pressure_sensor(vin)

    # The coordinator announces the derived isMoving sensor on a vehicle's
    # first GPS fix, which can come before this platform listened: from the
    # bootstrap seed, or the stream connecting before the platforms load.
    for vin in coordinator._motion_detector.get_tracked_vins():
        if coordinator._motion_detector.has_signaled_entity(vin):
            ensure_entity(vin, "vehicle.isMoving", from_signal=True)

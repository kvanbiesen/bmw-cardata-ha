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

"""State coordinator for BMW CarData streaming payloads."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from homeassistant.const import UnitOfLength
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.entity_registry import async_get as async_get_entity_registry
from homeassistant.helpers.event import async_call_later
from homeassistant.util.unit_conversion import DistanceConverter

from .condition_based_services import expand_condition_based_services
from .const import (
    ALLOWED_VINS_KEY,
    DESC_TRAVELLED_DISTANCE,
    DIAGNOSTIC_LOG_INTERVAL,
    DOMAIN,
    LOCATION_DESCRIPTORS,
    LOCATION_LATITUDE_DESCRIPTOR,
    LOCATION_LONGITUDE_DESCRIPTOR,
    MAGIC_SOC_DESCRIPTOR,
    PHASE_POLL_DELAY_SECONDS,
    PREDICTED_SOC_DESCRIPTOR,
)
from .coordinator_housekeeping import (
    async_handle_connection_event as _hk_connection_event,
    async_log_diagnostics as _hk_log_diagnostics,
)
from .debug import debug_enabled, developer_mode
from .descriptor_state import DescriptorState
from .device_info import (
    apply_basic_data as _di_apply_basic_data,
    get_derived_fuel_range as _di_get_derived_fuel_range,
    is_metadata_bev as _di_is_metadata_bev,
    restore_descriptor_state as _di_restore_descriptor_state,
)
from .fault_memory import expand_fault_memory
from .geo_utils import is_older_fix, paired_location
from .magic_soc import MagicSOCPredictor
from .message_utils import (
    is_within_catalogue_limits,
    normalize_boolean_value,
    sanitize_timestamp_string,
)
from .motion_detection import MotionDetector
from .pending_manager import PendingManager, UpdateBatcher
from .soc_prediction import SOCPredictor
from .soc_wiring import (
    anchor_driving_session as _sw_anchor_driving,
    end_driving_session as _sw_end_driving,
    get_magic_soc as _sw_get_magic_soc,
    get_magic_soc_attributes as _sw_get_magic_soc_attrs,
    get_predicted_soc as _sw_get_predicted_soc,
    needs_phase_count_poll,
    process_soc_descriptors,
)
from .units import normalize_unit
from .utils import get_externally_owned_vins, is_valid_vin, redact_vin

_LOGGER = logging.getLogger(__name__)


@dataclass
class CardataCoordinator:
    hass: HomeAssistant
    entry_id: str
    data: dict[str, dict[str, DescriptorState]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    device_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_message_at: datetime | None = None
    last_telematic_api_at: datetime | None = None
    connection_status: str = "connecting"
    last_disconnect_reason: str | None = None
    diagnostic_interval: int = DIAGNOSTIC_LOG_INTERVAL
    session_start_time: float = field(default=0.0, init=False)
    watchdog_task: asyncio.Task | None = field(default=None, init=False, repr=False)
    # Lock to protect concurrent access to data, names, and device_metadata
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    # Cache last sent derived isMoving state to avoid duplicate updates
    _last_derived_is_moving: dict[str, bool | None] = field(default_factory=dict, init=False)
    # Cache last BMW-provided vehicle.isMoving state (separate from GPS-derived)
    _last_bmw_is_moving: dict[str, bool | None] = field(default_factory=dict, init=False)
    # Cache last sent predicted SOC to avoid redundant dispatches during periodic updates
    _last_predicted_soc_sent: dict[str, float] = field(default_factory=dict, init=False)
    # Per-VIN timestamp of last MQTT message (unix time) for freshness gating
    _last_vin_message_at: dict[str, float] = field(default_factory=dict, init=False)
    # Per-VIN timestamp of last successful telematic API poll (unix time)
    _last_poll_at: dict[str, float] = field(default_factory=dict, init=False)
    # Per-VIN pending implausible odometer reading awaiting corroboration:
    # (value, unit)
    _mileage_pending_reading: dict[str, tuple[float, str | None]] = field(default_factory=dict, init=False)
    # VINs whose travelledDistance baseline came from HA's restored entity
    # state rather than a validated live reading - restore is unauthenticated
    # (see issue #405), so the next live reading replaces it unconditionally
    # instead of being checked against it.
    _mileage_restored_unconfirmed: set[str] = field(default_factory=set, init=False)

    # Debouncing and pending update management
    _update_debounce_handle: Callable[[], None] | None = field(default=None, init=False)
    # VIN -> pending phase count poll, cancelled if the charge restarts first
    _phase_poll_handles: dict[str, Callable[[], None]] = field(default_factory=dict, init=False)
    # VINs already asked about once for the charge they are running, so a charge
    # BMW never reports the end of costs one poll rather than one per heartbeat
    _charge_end_poll_asked: set[str] = field(default_factory=set, init=False)
    _debounce_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    # Set once the entry lets go of this coordinator. A message paho queued
    # before the stream stopped can still land afterwards, and must not arm
    # timers or send signals the next coordinator's platforms would receive.
    _stopped: bool = field(default=False, init=False)
    _pending_manager: UpdateBatcher = field(default_factory=UpdateBatcher, init=False)
    _DEBOUNCE_SECONDS: float = 5.0  # Update every 5 seconds max
    _MIN_CHANGE_THRESHOLD: float = 0.01  # Minimum change for numeric values
    # Odometer sanity guard: BMW's telematicData API always reports
    # vehicle.vehicle.travelledDistance with unit=null (confirmed against BMW's
    # own descriptor catalogue), and its backend is occasionally internally
    # inconsistent about which unit system (km vs mi) it used to compute the
    # raw number - producing a huge bogus spike when the value is actually the
    # existing mileage expressed in the other unit. A single legitimate update
    # should never move the odometer by more than this many km/mi.
    _MAX_PLAUSIBLE_MILEAGE_JUMP: float = 2000.0
    # Tiny negative tolerance for float jitter; the odometer should never truly decrease
    _MILEAGE_DECREASE_TOLERANCE: float = -1.0
    # How close a second, later reading must be to a previously-rejected one
    # to be treated as corroborating evidence of a genuine large jump
    _MILEAGE_CORROBORATION_TOLERANCE: float = 1.0
    _CLEANUP_INTERVAL: int = 10  # Run VIN cleanup every N diagnostic cycles
    _cleanup_counter: int = field(default=0, init=False)
    # Memory protection: limit total descriptors per VIN
    _MAX_DESCRIPTORS_PER_VIN: int = 1000  # Max unique descriptors stored per VIN
    _MAX_DESCRIPTOR_AGE_SECONDS: int = 604800  # 7 days - evict descriptors not updated in this time
    _descriptors_evicted_count: int = field(default=0, init=False)
    # A vehicle a message names for the first time is taken on as it comes,
    # which is how a car mapped as non-primary gets in at all. A broker that
    # lets others publish could name any number of them, each one a device, a
    # set of entities and a daily API poll, so there is a ceiling well above
    # what an account holds.
    _MAX_VINS: int = 20
    _vin_limit_reported: bool = field(default=False, init=False)
    # Track dispatcher exceptions to detect recurring issues (per-instance)
    _dispatcher_exception_count: int = field(default=0, init=False)
    _DISPATCHER_EXCEPTION_THRESHOLD: int = 10  # Class constant for threshold

    # Derived motion detection from GPS position changes
    # When vehicle.isMoving is not available, derive it from location staleness
    _motion_detector: MotionDetector = field(default_factory=MotionDetector, init=False)

    # SOC prediction during charging
    _soc_predictor: SOCPredictor = field(default_factory=SOCPredictor, init=False)

    # Magic SOC: driving consumption prediction
    _magic_soc: MagicSOCPredictor = field(default_factory=MagicSOCPredictor, init=False)

    # Whether Magic SOC sensor creation is enabled (off by default)
    enable_magic_soc: bool = field(default=False, init=False)

    # Whether optional daily-poll features are enabled (off by default)
    enable_charging_history: bool = field(default=False, init=False)
    enable_tyre_diagnosis: bool = field(default=False, init=False)

    # Storage for daily-poll data (VIN → parsed response)
    _charging_history: dict[str, list[dict[str, Any]]] = field(default_factory=dict, init=False)
    _tyre_diagnosis: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    # Callback set by sensor.py to create virtual sensors after platform setup
    _create_sensor_callback: Callable[[str, str], None] | None = field(default=None, init=False, repr=False)

    # Callback set by button.py to create consumption reset button when Magic SOC sensor is created
    _create_consumption_reset_callback: Callable[[str], None] | None = field(default=None, init=False, repr=False)

    # Pending operation tracking to prevent duplicate work
    _basic_data_pending: PendingManager[str] = field(default_factory=lambda: PendingManager("basic_data"), init=False)

    # VIN allow-list: only process telemetry for VINs that belong to this config entry
    # This prevents MQTT cross-contamination when multiple accounts share the same GCID
    _allowed_vins: set[str] = field(default_factory=set, init=False)
    # Flag to track if _allowed_vins has been initialized (distinguishes "not set" from "empty")
    _allowed_vins_initialized: bool = field(default=False, init=False)

    # Manual battery capacity (user input, takes priority over automatic detection)
    # Per-VIN storage: VIN -> capacity in kWh (None = not set, use auto-detection)
    _manual_battery_capacity: dict[str, float | None] = field(default_factory=dict, init=False)
    _manual_capacity_disabled: dict[str, bool] = field(default_factory=dict, init=False)

    # Manual tank capacity (user input, for computing fuel level percentage)
    # Per-VIN storage: VIN -> capacity in litres (None = not set)
    _manual_tank_capacity: dict[str, float | None] = field(default_factory=dict, init=False)
    _manual_tank_capacity_disabled: dict[str, bool] = field(default_factory=dict, init=False)

    # Cached signal strings (initialized in __post_init__ for performance)
    _signal_new_sensor: str = field(default="", init=False)
    _signal_new_binary: str = field(default="", init=False)
    _signal_update: str = field(default="", init=False)
    _signal_diagnostics: str = field(default="", init=False)
    _signal_new_image: str = field(default="", init=False)
    _signal_metadata: str = field(default="", init=False)
    _signal_efficiency_learning: str = field(default="", init=False)
    _signal_charging_history: str = field(default="", init=False)
    _signal_tyre_diagnosis: str = field(default="", init=False)

    def __post_init__(self) -> None:
        """Initialize cached values after dataclass creation."""
        self._signal_new_sensor = f"{DOMAIN}_{self.entry_id}_new_sensor"
        self._signal_new_binary = f"{DOMAIN}_{self.entry_id}_new_binary"
        self._signal_update = f"{DOMAIN}_{self.entry_id}_update"
        self._signal_diagnostics = f"{DOMAIN}_{self.entry_id}_diagnostics"
        self._signal_new_image = f"{DOMAIN}_{self.entry_id}_new_image"
        self._signal_metadata = f"{DOMAIN}_{self.entry_id}_metadata"
        self._signal_efficiency_learning = f"{DOMAIN}_{self.entry_id}_efficiency_learning"
        self._signal_charging_history = f"{DOMAIN}_{self.entry_id}_charging_history"
        self._signal_tyre_diagnosis = f"{DOMAIN}_{self.entry_id}_tyre_diagnosis"

    @property
    def signal_new_sensor(self) -> str:
        return self._signal_new_sensor

    @property
    def signal_new_binary(self) -> str:
        return self._signal_new_binary

    @property
    def signal_update(self) -> str:
        return self._signal_update

    @property
    def signal_diagnostics(self) -> str:
        return self._signal_diagnostics

    @property
    def signal_new_image(self) -> str:
        return self._signal_new_image

    @property
    def signal_metadata(self) -> str:
        return self._signal_metadata

    @property
    def signal_efficiency_learning(self) -> str:
        return self._signal_efficiency_learning

    @property
    def signal_charging_history(self) -> str:
        return self._signal_charging_history

    @property
    def signal_tyre_diagnosis(self) -> str:
        return self._signal_tyre_diagnosis

    # --- Daily-poll data access ---

    def update_charging_history(self, vin: str, sessions: list[dict[str, Any]]) -> None:
        """Store charging history and dispatch signal."""
        self._charging_history[vin] = sessions
        self._safe_dispatcher_send(self.signal_charging_history, vin)

    def has_charging_history(self, vin: str) -> bool:
        """Whether this coordinator has a response, including an empty history."""
        return vin in self._charging_history

    def get_charging_history(self, vin: str) -> list[dict[str, Any]]:
        """Return stored charging history for a VIN."""
        return self._charging_history.get(vin, [])

    def update_tyre_diagnosis(self, vin: str, data: dict[str, Any]) -> None:
        """Store tyre diagnosis and dispatch signal."""
        self._tyre_diagnosis[vin] = data
        self._safe_dispatcher_send(self.signal_tyre_diagnosis, vin)

    def has_tyre_diagnosis(self, vin: str) -> bool:
        """Whether this coordinator has a tyre diagnosis response for a VIN."""
        return vin in self._tyre_diagnosis

    def get_tyre_diagnosis(self, vin: str) -> dict[str, Any]:
        """Return stored tyre diagnosis for a VIN."""
        return self._tyre_diagnosis.get(vin, {})

    # --- Derived motion detection from GPS ---

    def _feed_paired_location(self, vin: str, *, polled: bool) -> None:
        """Hand the motion detector the vehicle's position once both halves of a fix are in.

        Done here rather than in the device tracker, which Home Assistant never
        adds when the user disables it: motion detection, trip-end polls and
        Magic SOC driving sessions all hang off it.
        """
        vehicle_state = self.data.get(vin, {})
        position = paired_location(
            vehicle_state.get(LOCATION_LATITUDE_DESCRIPTOR), vehicle_state.get(LOCATION_LONGITUDE_DESCRIPTOR)
        )
        if position is None:
            return
        if polled:
            # A poll says where the car was last seen, which may be hours ago.
            # It is no sign that the car is moving now.
            self._motion_detector.relocate(vin, *position)
            self._announce_is_moving(vin)
        else:
            self._update_location_tracking(vin, *position)

    def _announce_is_moving(self, vin: str) -> bool:
        """Have the isMoving binary sensor created on the first position of a vehicle.

        Returns whether this was the first.
        """
        if self._motion_detector.has_signaled_entity(vin):
            return False
        self._motion_detector.signal_entity_created(vin)
        self._safe_dispatcher_send(self.signal_new_binary, vin, "vehicle.isMoving")
        return True

    def _update_location_tracking(self, vin: str, lat: float, lon: float) -> bool:
        """Update location tracking and handle isMoving state changes.

        Called whenever a valid GPS pair arrives.
        Feeds the motion detector, handles isMoving entity creation and
        state change dispatch, and updates Magic SOC GPS tracking.

        Returns True if the motion detector considers this a significant move.
        """
        result = self._motion_detector.update_location(vin, lat, lon)

        # Handle isMoving entity creation and state changes
        if not self._announce_is_moving(vin):
            # Check if motion state actually changed
            current_state = self.get_derived_is_moving(vin)
            previous_state = self._last_derived_is_moving.get(vin)
            if current_state != previous_state:
                _LOGGER.debug(
                    "isMoving state changed for %s: %s -> %s",
                    redact_vin(vin),
                    previous_state,
                    current_state,
                )
                self._last_derived_is_moving[vin] = current_state
                self._safe_dispatcher_send(self.signal_update, vin, "vehicle.isMoving")

                # Trip ended (moving -> stopped)
                if previous_state is True and current_state is False:
                    runtime = self.hass.data.get(DOMAIN, {}).get(self.entry_id)
                    if runtime is not None:
                        runtime.request_trip_poll(vin)
                    self._end_driving_session_from_state(vin)
                    if self._magic_soc.has_signaled_magic_soc_entity(vin):
                        self._safe_dispatcher_send(self.signal_update, vin, MAGIC_SOC_DESCRIPTOR)

                # Trip started (stopped -> moving)
                if previous_state is not True and current_state is True:
                    self._anchor_driving_session_from_state(vin)
                    if self._magic_soc.has_signaled_magic_soc_entity(vin):
                        self._safe_dispatcher_send(self.signal_update, vin, MAGIC_SOC_DESCRIPTOR)

        self._magic_soc.update_driving_gps(vin, lat, lon)
        # Signal magic_soc update when GPS distance advances during driving
        # This ensures the sensor updates even when travelledDistance isn't arriving
        session = self._magic_soc._driving_sessions.get(vin)
        if session is not None and session.gps_distance_km > 0:
            if self._magic_soc.has_signaled_magic_soc_entity(vin):
                self._safe_dispatcher_send(self.signal_update, vin, MAGIC_SOC_DESCRIPTOR)
        return result

    def get_derived_is_moving(self, vin: str) -> bool | None:
        """Get derived motion state from GPS position tracking."""
        return self._motion_detector.is_moving(vin)

    def seconds_since_last_mqtt(self, vin: str) -> float | None:
        """Seconds since last MQTT message for this VIN, or None if never received."""
        last = self._last_vin_message_at.get(vin)
        if last is None:
            return None
        return time.time() - last

    def seconds_since_last_poll(self, vin: str) -> float | None:
        """Seconds since last telematic API poll for this VIN, or None if never polled."""
        last = self._last_poll_at.get(vin)
        if last is None:
            return None
        now = time.time()
        if last > now:
            # The clock went back since. Count from now rather than hold the
            # VIN off the stale list and inside the trip cooldown until the
            # clock catches up.
            self._last_poll_at[vin] = now
            return 0.0
        return now - last

    def record_telematic_poll(self, vin: str) -> None:
        """Record that a telematic API poll succeeded for this VIN."""
        self._last_poll_at[vin] = time.time()

    def poll_times(self) -> dict[str, float]:
        """Return the last successful poll time of each VIN, for storing."""
        return dict(self._last_poll_at)

    def restore_poll_times(self, stored: Any) -> None:
        """Take back stored poll times, so a restart does not poll every VIN at once.

        A time in the future comes from a clock that has since gone back and
        is left out, as the VIN then simply counts as never polled.
        """
        if not isinstance(stored, dict):
            return
        now = time.time()
        for vin, polled_at in stored.items():
            if isinstance(vin, str) and isinstance(polled_at, (int, float)) and 0 < polled_at <= now:
                self._last_poll_at.setdefault(vin, float(polled_at))

    def get_manual_battery_capacity(self, vin: str) -> float | None:
        """Get manual battery capacity for a VIN (user input).

        Returns None if not set, value is 0, or entity is disabled in the registry.
        """
        capacity = self._manual_battery_capacity.get(vin)
        if capacity is None:
            return None

        # Check if entity is disabled (cached per VIN, refreshed by refresh_manual_capacity_cache)
        if self._manual_capacity_disabled.get(vin, False):
            return None

        return capacity

    def refresh_manual_capacity_cache(self, vin: str) -> None:
        """Refresh the disabled-state cache for a VIN's manual capacity entity.

        Called once when the entity is added to HA, and when it is enabled/disabled.
        """
        from .const import MANUAL_CAPACITY_DESCRIPTOR

        entity_registry = async_get_entity_registry(self.hass)
        unique_id = f"{vin}_{MANUAL_CAPACITY_DESCRIPTOR}"
        entity_id = entity_registry.async_get_entity_id("number", DOMAIN, unique_id)

        disabled = False
        if entity_id:
            entity_entry = entity_registry.async_get(entity_id)
            if entity_entry and entity_entry.disabled_by is not None:
                disabled = True

        self._manual_capacity_disabled[vin] = disabled
        if disabled:
            _LOGGER.debug(
                "Manual battery capacity entity is disabled for %s - using auto-detection",
                redact_vin(vin),
            )

    def set_manual_battery_capacity(self, vin: str, capacity_kwh: float | None) -> None:
        """Set manual battery capacity for a VIN."""
        if capacity_kwh is None or capacity_kwh <= 0:
            self._manual_battery_capacity.pop(vin, None)
        else:
            self._manual_battery_capacity[vin] = capacity_kwh

    def get_manual_tank_capacity(self, vin: str) -> float | None:
        """Get manual tank capacity for a VIN (user input).

        Returns None if not set, value is 0, or entity is disabled in the registry.
        """
        capacity = self._manual_tank_capacity.get(vin)
        if capacity is None:
            return None

        if self._manual_tank_capacity_disabled.get(vin, False):
            return None

        return capacity

    def refresh_manual_tank_capacity_cache(self, vin: str) -> None:
        """Refresh the disabled-state cache for a VIN's manual tank capacity entity."""
        from .const import MANUAL_TANK_CAPACITY_DESCRIPTOR

        entity_registry = async_get_entity_registry(self.hass)
        unique_id = f"{vin}_{MANUAL_TANK_CAPACITY_DESCRIPTOR}"
        entity_id = entity_registry.async_get_entity_id("number", DOMAIN, unique_id)

        disabled = False
        if entity_id:
            entity_entry = entity_registry.async_get(entity_id)
            if entity_entry and entity_entry.disabled_by is not None:
                disabled = True

        self._manual_tank_capacity_disabled[vin] = disabled

    def set_manual_tank_capacity(self, vin: str, capacity_litres: float | None) -> None:
        """Set manual tank capacity for a VIN."""
        if capacity_litres is None or capacity_litres <= 0:
            self._manual_tank_capacity.pop(vin, None)
        else:
            self._manual_tank_capacity[vin] = capacity_litres

    # --- Delegates to device_info.py ---

    def _is_metadata_bev(self, vin: str) -> bool:
        """Check if vehicle metadata identifies this as a BEV (not PHEV/ICE)."""
        return _di_is_metadata_bev(self.device_metadata, vin)

    def get_derived_fuel_range(self, vin: str) -> float | None:
        """Get derived fuel/petrol range for hybrid vehicles (total - electric)."""
        if self._is_metadata_bev(vin):
            return None
        return _di_get_derived_fuel_range(self.data.get(vin))

    # --- Delegates to soc_wiring.py ---

    def get_predicted_soc(self, vin: str) -> float | None:
        """Get predicted SOC during charging, or BMW SOC when not charging."""
        return _sw_get_predicted_soc(self._soc_predictor, vin, self.data.get(vin))

    def get_magic_soc_attributes(self, vin: str) -> dict[str, Any]:
        """Get extra state attributes for the Magic SOC sensor."""
        return _sw_get_magic_soc_attrs(self._soc_predictor, self._magic_soc, vin, self.data.get(vin))

    def get_magic_soc(self, vin: str) -> float | None:
        """Get Magic SOC prediction for driving and charging."""
        return _sw_get_magic_soc(self._soc_predictor, self._magic_soc, vin, self.data.get(vin))

    def _anchor_driving_session_from_state(self, vin: str) -> None:
        """Anchor driving session from stored vehicle state."""
        vehicle_state = self.data.get(vin)
        if vehicle_state:
            manual_cap = self.get_manual_battery_capacity(vin)
            _sw_anchor_driving(self._magic_soc, self._soc_predictor, vin, vehicle_state, manual_cap)

    def _end_driving_session_from_state(self, vin: str) -> None:
        """End driving session from stored vehicle state."""
        vehicle_state = self.data.get(vin)
        if vehicle_state:
            _sw_end_driving(self._magic_soc, vin, vehicle_state)

    # --- Efficiency learning ---

    def get_efficiency_learning_attributes(self, vin: str) -> dict[str, Any]:
        """Get efficiency learning attributes for diagnostic sensor.

        Returns:
            Dictionary with current_charging info and charging_profiles matrix
        """
        learned = self._soc_predictor.get_learned_efficiency(vin)
        if not learned:
            return {}

        # Get current charging info if active
        current_charging: dict[str, Any] = {"active": False}
        if self._soc_predictor.is_charging(vin):
            session = self._soc_predictor._sessions.get(vin)
            if session:
                current_charging = {
                    "active": True,
                    "anchor_soc": session.anchor_soc,
                    "target_soc": session.target_soc if session.target_soc else "unknown",
                    "phases": session.phases,
                    "phases_source": session.phases_source,
                    "charging_method": session.charging_method,
                }

        # Build charging profiles matrix
        charging_profiles = {}
        for condition, entry in learned.efficiency_matrix.items():
            if condition.phases == 0:
                key = f"DC/{condition.voltage_bracket}V"
            else:
                key = f"{condition.phases}P/{condition.voltage_bracket}V/{condition.current_bracket}A"
            charging_profiles[key] = {
                "efficiency": round(entry.efficiency * 100, 2),
                "sessions": entry.sample_count,
                "std_dev": self._calculate_std(entry.history) if len(entry.history) >= 2 else 0.0,
                "trend": self._get_trend(entry.history) if len(entry.history) >= 3 else "stable",
            }

        return {
            "current_charging": current_charging,
            "charging_profiles": charging_profiles,
        }

    def _calculate_std(self, values: list[float]) -> float:
        """Calculate standard deviation of values."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return round(variance**0.5 * 100, 2)  # Convert to percentage points

    def _get_trend(self, history: list[float]) -> str:
        """Get trend from recent history (last 3 values)."""
        if len(history) < 3:
            return "stable"
        recent = history[-3:]
        if all(recent[i] > recent[i - 1] for i in range(1, len(recent))):
            return "increasing"
        if all(recent[i] < recent[i - 1] for i in range(1, len(recent))):
            return "decreasing"
        return "stable"

    # --- Dispatcher ---

    def _safe_dispatcher_send(self, signal: str, *args: Any) -> None:
        """Send dispatcher signal with exception protection."""
        try:
            async_dispatcher_send(self.hass, signal, *args)
            if self._dispatcher_exception_count > 0:
                self._dispatcher_exception_count = 0
        except Exception as err:
            self._dispatcher_exception_count += 1
            _LOGGER.exception("Exception in dispatcher signal %s handler: %s", signal, err)

            if self._dispatcher_exception_count == self._DISPATCHER_EXCEPTION_THRESHOLD:
                _LOGGER.error(
                    "Dispatcher exceptions threshold reached (%d consecutive failures). "
                    "This indicates a bug in a signal handler that should be investigated.",
                    self._dispatcher_exception_count,
                )

            if developer_mode():
                raise

    # --- Message handling ---

    async def async_handle_message(self, payload: dict[str, Any], *, is_telematic: bool = False) -> None:
        if self._stopped:
            return
        vin = payload.get("vin")
        data = payload.get("data") or {}
        if not vin or not isinstance(data, dict):
            return

        # BMW writes a VIN in capitals. Taken in lower case as well, the same
        # car would come in a second time as a vehicle of its own.
        if not is_valid_vin(vin) or vin != vin.upper():
            _LOGGER.warning("Rejecting message with invalid VIN format: %s", redact_vin(vin))
            return

        if vin not in self._allowed_vins and vin not in self.data:
            if len(self._allowed_vins | self.data.keys()) >= self._MAX_VINS:
                # Once is enough: whoever sends these can send a great many.
                log = _LOGGER.debug if self._vin_limit_reported else _LOGGER.warning
                self._vin_limit_reported = True
                log(
                    "Ignoring vehicle %s: entry %s already has %d vehicles, the most it takes on",
                    redact_vin(vin),
                    self.entry_id,
                    self._MAX_VINS,
                )
                return

        if self._allowed_vins_initialized and vin not in self._allowed_vins:
            _LOGGER.debug(
                "MQTT VIN dedup: VIN %s not in allowed list (%d VINs) for entry %s",
                redact_vin(vin),
                len(self._allowed_vins),
                self.entry_id,
            )
            other_vins = get_externally_owned_vins(self.hass, exclude_entry_id=self.entry_id)
            _LOGGER.debug(
                "MQTT VIN dedup: other entries own %d VIN(s): %s",
                len(other_vins),
                [redact_vin(v) for v in other_vins],
            )
            if vin in other_vins:
                _LOGGER.debug(
                    "MQTT VIN dedup: rejecting VIN %s - already registered by another entry",
                    redact_vin(vin),
                )
                return
            self._allowed_vins.add(vin)
            _LOGGER.info(
                "MQTT VIN dedup: dynamically claimed VIN %s for entry %s (now has %d VINs)",
                redact_vin(vin),
                self.entry_id,
                len(self._allowed_vins),
            )

            # Persist the claim so it survives restart. Without this, the restore
            # logic in lifecycle evicted the device for this VIN on every HA start
            # because entry.data still held the pre-claim allowed list (issue #402).
            # Function-level import: runtime.py imports coordinator.py at module
            # level, so a top-level import here would be circular.
            from .runtime import async_update_entry_data

            entry = self.hass.config_entries.async_get_entry(self.entry_id)
            if entry is not None:
                await async_update_entry_data(self.hass, entry, {ALLOWED_VINS_KEY: sorted(self._allowed_vins)})
                _LOGGER.debug(
                    "Persisted dynamically claimed VIN %s to entry data",
                    redact_vin(vin),
                )
            else:
                _LOGGER.debug(
                    "Entry %s not found; claim for VIN %s kept in-memory only",
                    self.entry_id,
                    redact_vin(vin),
                )

        if len(data) > self._MAX_DESCRIPTORS_PER_VIN:
            _LOGGER.warning(
                "Rejecting message with too many descriptors (%d > %d) for VIN %s",
                len(data),
                self._MAX_DESCRIPTORS_PER_VIN,
                redact_vin(vin),
            )
            return

        async with self._lock:
            immediate_updates, schedule_debounce = await self._async_handle_message_locked(
                vin, data, is_telematic=is_telematic
            )

        if immediate_updates:
            self._feed_paired_location(vin, polled=is_telematic)
        for update_vin, descriptor in immediate_updates:
            self._safe_dispatcher_send(self.signal_update, update_vin, descriptor)

        if schedule_debounce:
            await self._async_schedule_debounced_update()

    async def _async_handle_message_locked(
        self, vin: str, data: dict[str, Any], *, is_telematic: bool = False
    ) -> tuple[list[tuple[str, str]], bool]:
        """Handle message while holding the lock."""
        redacted_vin = redact_vin(vin)
        vehicle_state = self.data.setdefault(vin, {})
        new_binary: list[str] = []
        new_sensor: list[str] = []
        immediate_updates: list[tuple[str, str]] = []
        schedule_debounce = False
        # The SOC wiring reads the raw payload a second time, so whatever the
        # odometer checks below decide has to reach it too. A reading they
        # threw out would otherwise still drive motion detection and reset the
        # Magic SOC trip baseline, and one they converted between miles and
        # kilometres would arrive on the wrong scale.
        mileage_rejected = False
        mileage_resolved: tuple[float, str | None] | None = None

        if not is_telematic:
            # None of this describes an API poll. It says the stream is alive
            # and when it last delivered, which is what the diagnostic sensors
            # are read for when someone is working out whether a car has gone
            # quiet or the stream has died. A poll answering on the stream's
            # behalf makes a dead stream look healthy, and the poll has a clock
            # of its own in last_telematic_api_at.
            self.last_message_at = datetime.now(UTC)
            self._last_vin_message_at[vin] = time.time()

            if self.connection_status != "connected":
                self.connection_status = "connected"
                self.last_disconnect_reason = None

        if debug_enabled():
            _LOGGER.debug("Processing message for VIN %s: %s", redacted_vin, list(data.keys()))

        # The service schedule arrives as one JSON list and the fault memory as
        # XML; turn both into states before anything else looks at the message.
        data = expand_fault_memory(expand_condition_based_services(data))

        for descriptor, descriptor_payload in data.items():
            if not isinstance(descriptor_payload, dict):
                continue
            value = normalize_boolean_value(descriptor, descriptor_payload.get("value"))
            attributes = descriptor_payload.get("attributes")
            unit = normalize_unit(descriptor_payload.get("unit"))
            raw_timestamp = descriptor_payload.get("timestamp")
            timestamp = sanitize_timestamp_string(raw_timestamp)
            if value is None:
                continue

            if not is_within_catalogue_limits(descriptor, value):
                _LOGGER.debug(
                    "Ignoring out of range %s for VIN %s: %s",
                    descriptor,
                    redacted_vin,
                    value,
                )
                continue

            if is_telematic and descriptor in LOCATION_DESCRIPTORS:
                # The stream may have brought a later position than the one
                # BMW's API still answers with.
                held = vehicle_state.get(descriptor)
                if held is not None and is_older_fix(timestamp, held.timestamp):
                    _LOGGER.debug("Ignoring older polled %s for VIN %s", descriptor, redacted_vin)
                    # Still answered for, so not to be dropped as abandoned
                    held.last_seen = time.time()
                    continue

            if descriptor == "vehicle.vehicle.preConditioning.activity":
                _LOGGER.debug("Preconditioning activity for %s: %s", redacted_vin, value)

            is_new = descriptor not in vehicle_state

            if is_new and len(vehicle_state) >= self._MAX_DESCRIPTORS_PER_VIN:
                _LOGGER.warning(
                    "VIN %s at descriptor limit (%d), ignoring new descriptor: %s",
                    redact_vin(vin),
                    self._MAX_DESCRIPTORS_PER_VIN,
                    descriptor,
                )
                self._descriptors_evicted_count += 1
                continue

            if descriptor == DESC_TRAVELLED_DISTANCE and isinstance(value, str):
                # BMW's telematicData API sometimes reports this descriptor's
                # numeric value as a JSON string rather than a number; coerce
                # it so the plausibility checks below (and the sensor's
                # total_increasing statistics) see a real float.
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    pass

            if descriptor == DESC_TRAVELLED_DISTANCE and isinstance(value, (int, float)):
                _LOGGER.debug(
                    "Mileage reading for VIN %s: value=%s unit=%s source=%s",
                    redacted_vin,
                    value,
                    unit,
                    "telematic_poll" if is_telematic else "mqtt",
                )
                if not is_new:
                    accept, resolved_unit, resolved_value = self._resolve_mileage_reading(
                        vin, redacted_vin, value, unit, is_telematic
                    )
                    if not accept:
                        mileage_rejected = True
                        continue
                    unit = resolved_unit
                    value = resolved_value
                    mileage_resolved = (resolved_value, resolved_unit)

            # Preserve existing unit when new message doesn't include one
            if unit is None and not is_new:
                existing = vehicle_state.get(descriptor)
                if existing is not None and existing.unit is not None:
                    unit = existing.unit

            if descriptor in (LOCATION_LATITUDE_DESCRIPTOR, LOCATION_LONGITUDE_DESCRIPTOR):
                value_changed = True
            elif descriptor == DESC_TRAVELLED_DISTANCE:
                value_changed = is_new or self._is_significant_mileage_change(vin, value, unit)
            else:
                value_changed = is_new or self._is_significant_change(vin, descriptor, value)
            if not value_changed and attributes is not None:
                # A CBS item can keep its status while its due date or
                # remaining distance moves on.
                existing = vehicle_state.get(descriptor)
                value_changed = existing is None or existing.attributes != attributes

            vehicle_state[descriptor] = DescriptorState(
                value=value, unit=unit, timestamp=timestamp, last_seen=time.time(), attributes=attributes
            )

            if descriptor == "vehicle.vehicleIdentification.basicVehicleData" and isinstance(value, dict):
                self.apply_basic_data(vin, value)

            if is_new:
                if isinstance(value, bool):
                    new_binary.append(descriptor)
                else:
                    new_sensor.append(descriptor)

            if value_changed:
                if descriptor in (LOCATION_LATITUDE_DESCRIPTOR, LOCATION_LONGITUDE_DESCRIPTOR):
                    immediate_updates.append((vin, descriptor))
                else:
                    if self._pending_manager.add_update(vin, descriptor):
                        schedule_debounce = True
                        if debug_enabled():
                            _LOGGER.debug(
                                "Added to pending: %s (total pending: %d)",
                                descriptor.split(".")[-1],
                                self._pending_manager.get_total_count(),
                            )

        if new_sensor:
            for item in new_sensor:
                if self._pending_manager.add_new_sensor(vin, item):
                    schedule_debounce = True

        if new_binary:
            for item in new_binary:
                if self._pending_manager.add_new_binary(vin, item):
                    schedule_debounce = True

        # Check if fuel range sensor needs creation or update (HYBRID VEHICLES ONLY)
        fuel_range_dependencies = (
            "vehicle.drivetrain.lastRemainingRange",
            "vehicle.drivetrain.electricEngine.kombiRemainingElectricRange",
        )
        fuel_range_descriptor = "vehicle.drivetrain.fuelSystem.remainingFuelRange"

        fuel_range_dependency_updated = any(dep in data for dep in fuel_range_dependencies)

        if fuel_range_dependency_updated:
            if self.get_derived_fuel_range(vin) is not None:
                if fuel_range_descriptor in vehicle_state:
                    if self._pending_manager.add_update(vin, fuel_range_descriptor):
                        schedule_debounce = True
                        if debug_enabled():
                            _LOGGER.debug("Fuel range dependency changed, queuing update for %s", redact_vin(vin))
                else:
                    if self._pending_manager.add_new_sensor(vin, fuel_range_descriptor):
                        schedule_debounce = True

        # Delegate all SOC-related descriptor processing
        if process_soc_descriptors(
            self,
            vin,
            self._mileage_corrected(data, mileage_rejected, mileage_resolved),
            vehicle_state,
            is_telematic=is_telematic,
        ):
            schedule_debounce = True

        return immediate_updates, schedule_debounce

    @staticmethod
    def _mileage_corrected(
        data: dict[str, Any],
        rejected: bool,
        resolved: tuple[float, str | None] | None,
    ) -> dict[str, Any]:
        """Return the message as the odometer checks left it.

        The same payload is walked twice, once here and once by the SOC
        wiring, and only the first pass knows whether a travelledDistance
        reading survived. Hand the second pass the verdict rather than the raw
        number: the original dictionary is returned untouched whenever there
        is nothing to say, which is every message that does not carry a
        corrected odometer.
        """
        if rejected:
            return {key: value for key, value in data.items() if key != DESC_TRAVELLED_DISTANCE}

        if resolved is None:
            return data

        raw = data.get(DESC_TRAVELLED_DISTANCE)
        resolved_value, resolved_unit = resolved
        if not isinstance(raw, dict) or raw.get("value") == resolved_value:
            return data

        corrected = dict(data)
        corrected[DESC_TRAVELLED_DISTANCE] = {**raw, "value": resolved_value, "unit": resolved_unit}
        return corrected

    def _resolve_mileage_reading(
        self, vin: str, redacted_vin: str, value: float, unit: str | None, is_telematic: bool
    ) -> tuple[bool, str | None, float]:
        """Validate a travelledDistance reading. Returns (accept, unit, value)."""
        existing_state = self.data.get(vin, {}).get(DESC_TRAVELLED_DISTANCE)
        existing_value = existing_state.value if existing_state is not None else None
        existing_unit = existing_state.unit if existing_state is not None else None

        # Normalize into the stored unit so mi/km readings compare on the same scale (#429)
        compare_value = value
        store_unit = unit if unit is not None else existing_unit
        if (
            unit is not None
            and unit != existing_unit
            and unit in (UnitOfLength.MILES, UnitOfLength.KILOMETERS)
            and existing_unit in (UnitOfLength.MILES, UnitOfLength.KILOMETERS)
        ):
            compare_value = DistanceConverter.convert(value, unit, existing_unit)
            store_unit = existing_unit

        if not isinstance(existing_value, (int, float)):
            return True, store_unit, compare_value

        if vin in self._mileage_restored_unconfirmed:
            # MQTT reports this descriptor with a real, trustworthy unit, so
            # the first MQTT reading after a restore can win unconditionally
            # and become the new trusted baseline - only then is the VIN
            # actually healed. Telematic polls can't be trusted the same way
            # (BMW always reports unit=null there and can be internally
            # inconsistent about km vs mi), so a poll must not clear this
            # flag: doing so would stop a later, genuine MQTT reading from
            # ever getting this fast-track treatment. Fall through to the
            # normal plausibility checks below instead.
            if not is_telematic:
                self._mileage_restored_unconfirmed.discard(vin)
                self._mileage_pending_reading.pop(vin, None)
                return True, store_unit, compare_value

        delta = compare_value - existing_value
        if self._MILEAGE_DECREASE_TOLERANCE <= delta <= self._MAX_PLAUSIBLE_MILEAGE_JUMP:
            self._mileage_pending_reading.pop(vin, None)
            return True, store_unit, compare_value

        # Implausible jump. BMW's telematicData API always reports this
        # descriptor with unit=null, so when we don't know the incoming unit,
        # check whether the raw number is actually the existing mileage
        # computed in the other unit system - a known BMW backend
        # inconsistency (see issue #405).
        if unit is None and existing_unit in (UnitOfLength.MILES, UnitOfLength.KILOMETERS):
            other_unit = UnitOfLength.KILOMETERS if existing_unit == UnitOfLength.MILES else UnitOfLength.MILES
            converted = DistanceConverter.convert(value, other_unit, existing_unit)

            converted_delta = converted - existing_value
            if self._MILEAGE_DECREASE_TOLERANCE <= converted_delta <= self._MAX_PLAUSIBLE_MILEAGE_JUMP:
                self._mileage_pending_reading.pop(vin, None)
                # Stored in the unit already there, as a reading labelled with
                # the other unit is (#429). Kept in the other unit, it would
                # switch the odometer to that unit for good, since every
                # correctly labelled reading after it is converted into it.
                _LOGGER.warning(
                    "Correcting unit-mismatched odometer reading for VIN %s: unlabelled raw value %s "
                    "matches the existing %s %s when treated as %s; storing as %.1f %s",
                    redacted_vin,
                    value,
                    existing_value,
                    existing_unit,
                    other_unit,
                    converted,
                    existing_unit,
                )
                return True, existing_unit, converted

        # Not resolvable as a unit-swap. Require a second, corroborating
        # reading before accepting a jump this large - a single implausible
        # number could be any kind of data glitch, not necessarily a real
        # long-distance trip.
        pending = self._mileage_pending_reading.get(vin)
        if (
            pending is not None
            and pending[1] == store_unit
            and abs(compare_value - pending[0]) < self._MILEAGE_CORROBORATION_TOLERANCE
        ):
            self._mileage_pending_reading.pop(vin, None)
            _LOGGER.warning(
                "Odometer for VIN %s changed by an implausible amount (%s %s -> %s %s) but a second, "
                "independent reading agrees; accepting as genuine",
                redacted_vin,
                existing_value,
                existing_unit,
                compare_value,
                store_unit,
            )
            return True, store_unit, compare_value

        self._mileage_pending_reading[vin] = (compare_value, store_unit)
        _LOGGER.warning(
            "Ignoring implausible odometer reading for VIN %s: %s %s -> %s %s; keeping previous value "
            "pending a corroborating reading",
            redacted_vin,
            existing_value,
            existing_unit,
            compare_value,
            store_unit,
        )
        return False, None, 0.0

    def _is_significant_change(self, vin: str, descriptor: str, new_value: Any) -> bool:
        """Check if value change is significant enough to send to sensors."""
        current_state = self.get_state(vin, descriptor)

        if not current_state:
            return True

        old_value = current_state.value

        if old_value == new_value:
            return False

        if isinstance(new_value, (int, float)) and isinstance(old_value, (int, float)):
            if abs(new_value - old_value) < self._MIN_CHANGE_THRESHOLD:
                return False

        return True

    def _is_significant_mileage_change(self, vin: str, new_value: Any, new_unit: str | None) -> bool:
        """Unit-aware significant-change check for travelledDistance.

        A plain numeric diff (as used by _is_significant_change) would treat
        every legitimate km/mi unit tag change as a huge jump; convert to a
        common unit before comparing.
        """
        current_state = self.get_state(vin, DESC_TRAVELLED_DISTANCE)
        if not current_state:
            return True

        old_value = current_state.value
        if not isinstance(new_value, (int, float)) or not isinstance(old_value, (int, float)):
            return old_value != new_value

        comparable_value = new_value
        if (
            new_unit != current_state.unit
            and new_unit in (UnitOfLength.MILES, UnitOfLength.KILOMETERS)
            and current_state.unit in (UnitOfLength.MILES, UnitOfLength.KILOMETERS)
        ):
            comparable_value = DistanceConverter.convert(new_value, new_unit, current_state.unit)

        return abs(comparable_value - old_value) >= self._MIN_CHANGE_THRESHOLD

    def schedule_phase_count_poll(self, vin: str) -> None:
        """Ask BMW for the AC phase count shortly after a charge starts.

        Some vehicles never send phaseNumber over the stream, and BMW resets it
        to one phase when a charge ends, so the count on hand when the next
        charge starts is the one the last charge left behind and only a poll
        replaces it.  A charge that already knows its count needs nothing, which
        is checked again when the request falls due: a vehicle that does report
        the count has done so long before then.

        The request is deferred rather than made at once because BMW answers it
        from its own snapshot of the vehicle, which lags the transition. It goes
        out on its own cooldown rather than the trip-end one: a poll taken before
        this charge began cannot carry its phase count, so counting it would drop
        the request for nothing, which is what a poll on arriving home does to the
        charge that follows it.
        """
        if self._stopped:
            return
        if not needs_phase_count_poll(self.data.get(vin, {})):
            return

        handle = self._phase_poll_handles.pop(vin, None)
        if handle is not None:
            handle()

        @callback
        def _request(_now: datetime) -> None:
            self._phase_poll_handles.pop(vin, None)
            if not self._soc_predictor.is_charging(vin):
                return
            # A phase count means nothing to a DC charge, and the method is
            # settled by now even when it arrived after the status did.
            if self._soc_predictor.get_charging_method(vin) == "DC":
                return
            if not needs_phase_count_poll(self.data.get(vin, {})):
                return
            runtime = self.hass.data.get(DOMAIN, {}).get(self.entry_id)
            if runtime is None:
                return
            if runtime.request_phase_poll(vin):
                _LOGGER.debug(
                    "No phase count for the charge running on %s, requested an API poll",
                    redact_vin(vin),
                )

        self._phase_poll_handles[vin] = async_call_later(self.hass, PHASE_POLL_DELAY_SECONDS, _request)

    async def _async_schedule_debounced_update(self) -> None:
        """Schedule debounced coordinator update."""
        async with self._debounce_lock:
            if self._update_debounce_handle is not None or self._stopped:
                return

            self._update_debounce_handle = async_call_later(
                self.hass, self._DEBOUNCE_SECONDS, self._execute_debounced_update
            )

    async def _execute_debounced_update(self, _now=None) -> None:
        """Execute the debounced batch update."""
        async with self._debounce_lock:
            self._update_debounce_handle = None

        if debug_enabled():
            pending_count = self._pending_manager.get_total_count()
            _LOGGER.debug("Debounce timer fired, pending items: %d", pending_count)

        snapshot = self._pending_manager.snapshot_and_clear()

        if debug_enabled():
            total_updates = sum(len(descriptors) for descriptors in snapshot.updates.values())
            total_new_sensors = sum(len(descriptors) for descriptors in snapshot.new_sensors.values())
            total_new_binary = sum(len(descriptors) for descriptors in snapshot.new_binary.values())
            _LOGGER.debug(
                "Debounced coordinator update executed: %d updates, %d new sensors, %d new binary",
                total_updates,
                total_new_sensors,
                total_new_binary,
            )

        for vin, update_descriptors in snapshot.updates.items():
            for descriptor in update_descriptors:
                self._safe_dispatcher_send(self.signal_update, vin, descriptor)

        for vin, sensor_descriptors in snapshot.new_sensors.items():
            for descriptor in sensor_descriptors:
                self._safe_dispatcher_send(self.signal_new_sensor, vin, descriptor)
                if descriptor == MAGIC_SOC_DESCRIPTOR and self._create_consumption_reset_callback:
                    self._create_consumption_reset_callback(vin)

        for vin, binary_descriptors in snapshot.new_binary.items():
            for descriptor in binary_descriptors:
                self._safe_dispatcher_send(self.signal_new_binary, vin, descriptor)

        self._safe_dispatcher_send(self.signal_diagnostics)

    # --- State access ---

    def get_state(self, vin: str, descriptor: str) -> DescriptorState | None:
        """Get state for a descriptor (sync version for entity property access)."""
        try:
            if descriptor == PREDICTED_SOC_DESCRIPTOR:
                predicted_soc = self.get_predicted_soc(vin)
                if predicted_soc is not None:
                    return DescriptorState(value=round(predicted_soc, 1), unit="%", timestamp=None)
                return None

            if descriptor == MAGIC_SOC_DESCRIPTOR:
                magic_soc = self.get_magic_soc(vin)
                if magic_soc is not None:
                    return DescriptorState(value=round(magic_soc, 1), unit="%", timestamp=None)
                return None

            if descriptor == "vehicle.drivetrain.fuelSystem.remainingFuelRange":
                fuel_range = self.get_derived_fuel_range(vin)
                if fuel_range is not None:
                    return DescriptorState(value=fuel_range, unit="km", timestamp=None)
                return None

            if descriptor == "vehicle.isMoving":
                derived = self.get_derived_is_moving(vin)
                if derived is not None:
                    return DescriptorState(value=derived, unit=None, timestamp=None)
                vehicle_data = self.data.get(vin)
                if vehicle_data:
                    state = vehicle_data.get(descriptor)
                    if state is not None:
                        return DescriptorState(value=state.value, unit=state.unit, timestamp=state.timestamp)
                return None

            vehicle_data = self.data.get(vin)
            if not vehicle_data:
                return None

            state = vehicle_data.get(descriptor)
            if not state:
                return None

            return DescriptorState(
                value=state.value,
                unit=state.unit,
                timestamp=state.timestamp,
                attributes=dict(state.attributes) if state.attributes else None,
            )
        except (KeyError, RuntimeError, AttributeError, TypeError):
            return None

    def iter_descriptors(self, *, binary: bool) -> list[tuple[str, str]]:
        """Iterate over descriptors (sync version for platform setup)."""
        result: list[tuple[str, str]] = []
        try:
            data_snapshot = list(self.data.items())
            for vin, descriptors in data_snapshot:
                try:
                    descriptors_snapshot = list(descriptors.items())
                    for descriptor, descriptor_state in descriptors_snapshot:
                        try:
                            if isinstance(descriptor_state.value, bool) == binary:
                                result.append((vin, descriptor))
                        except (AttributeError, TypeError):
                            continue
                except (RuntimeError, AttributeError):
                    continue
        except RuntimeError:
            pass
        return result

    # --- Delegates to coordinator_housekeeping.py ---

    async def async_handle_connection_event(self, status: str, reason: str | None = None) -> None:
        await _hk_connection_event(self, status, reason)

    async def _async_log_diagnostics(self) -> None:
        """Thread-safe async version of diagnostics logging."""
        await _hk_log_diagnostics(self)

    # --- Watchdog lifecycle ---

    async def async_start_watchdog(self) -> None:
        if self.watchdog_task:
            return
        self.watchdog_task = self.hass.loop.create_task(self._watchdog_loop())

    async def async_stop_watchdog(self) -> None:
        self._stopped = True
        if self.watchdog_task:
            self.watchdog_task.cancel()
            try:
                await self.watchdog_task
            except asyncio.CancelledError:
                pass
            self.watchdog_task = None

        for handle in self._phase_poll_handles.values():
            handle()
        self._phase_poll_handles.clear()

        async with self._debounce_lock:
            if self._update_debounce_handle is not None:
                self._update_debounce_handle()
                self._update_debounce_handle = None
            self._pending_manager.snapshot_and_clear()

    async def _watchdog_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.diagnostic_interval)
                await self._async_log_diagnostics()
        except asyncio.CancelledError:
            return

    # --- Delegates to device_info.py ---

    def restore_descriptor_state(
        self,
        vin: str,
        descriptor: str,
        value: Any,
        unit: str | None,
        timestamp: str | None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Restore descriptor state from saved data. Must be called while holding _lock."""
        _di_restore_descriptor_state(self.data, vin, descriptor, value, unit, timestamp, attributes)
        if descriptor == DESC_TRAVELLED_DISTANCE:
            self._mileage_restored_unconfirmed.add(vin)

    async def async_restore_descriptor_state(
        self,
        vin: str,
        descriptor: str,
        value: Any,
        unit: str | None,
        timestamp: str | None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Thread-safe async version of restore_descriptor_state."""
        async with self._lock:
            self.restore_descriptor_state(vin, descriptor, value, unit, timestamp, attributes)

    def apply_basic_data(self, vin: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Apply basic data to coordinator. Must be called while holding _lock or from locked context."""
        return _di_apply_basic_data(
            vin,
            payload,
            self.device_metadata,
            self.names,
            self._magic_soc,
            self._safe_dispatcher_send,
            self.entry_id,
        )

    async def async_apply_basic_data(self, vin: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Thread-safe async version of apply_basic_data with deduplication."""
        if not await self._basic_data_pending.acquire(vin):
            return None

        try:
            async with self._lock:
                return self.apply_basic_data(vin, payload)
        finally:
            await self._basic_data_pending.release(vin)

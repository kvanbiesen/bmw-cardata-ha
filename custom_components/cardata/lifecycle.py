# Copyright (c) 2025, Renaud Allard <renaud@allard.it>, Kris Van Biesen <kvanbiesen@gmail.com>, fdebrus, Jyri Saukkonen <jyri.saukkonen+jjyksi@gmail.com>, Tobias Kritten <mail@tobiaskritten.de>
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

"""Setup and unload orchestration for the BMW CarData integration."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from typing import Any

import aiohttp
from homeassistant.components import persistent_notification
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_STOP, Platform
from homeassistant.core import Event, HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.storage import Store

from . import stream_reconnect
from .auth import (
    TOKEN_EXPIRY_BUFFER_SECONDS,
    async_ensure_container_for_entry,
    async_token_refresh_loop,
    container_signature_outdated,
    handle_stream_error,
    is_token_expired,
    refresh_tokens_for_entry,
)
from .bootstrap import async_run_bootstrap
from .const import (
    ALLOWED_VINS_KEY,
    BOOTSTRAP_COMPLETE,
    DEBUG_LOG,
    DEFAULT_CUSTOM_MQTT_PORT,
    DEFAULT_CUSTOM_MQTT_TOPIC_PREFIX,
    DEFAULT_REFRESH_INTERVAL,
    DEFAULT_STREAM_HOST,
    DEFAULT_STREAM_PORT,
    DEFAULT_TRIP_POLL_COOLDOWN_MINUTES,
    DESC_FUEL_LEVEL,
    DESC_REMAINING_FUEL,
    DIAGNOSTIC_LOG_INTERVAL,
    DOMAIN,
    LAST_POLL_BY_VIN_KEY,
    MAGIC_SOC_DESCRIPTOR,
    MQTT_KEEPALIVE,
    OPTION_CUSTOM_MQTT_ENABLED,
    OPTION_CUSTOM_MQTT_HOST,
    OPTION_CUSTOM_MQTT_PASSWORD,
    OPTION_CUSTOM_MQTT_PORT,
    OPTION_CUSTOM_MQTT_TLS,
    OPTION_CUSTOM_MQTT_TOPIC_PREFIX,
    OPTION_CUSTOM_MQTT_USERNAME,
    OPTION_DEBUG_LOG,
    OPTION_DIAGNOSTIC_INTERVAL,
    OPTION_ENABLE_CHARGING_HISTORY,
    OPTION_ENABLE_MAGIC_SOC,
    OPTION_ENABLE_TRIP_POLL,
    OPTION_ENABLE_TYRE_DIAGNOSIS,
    OPTION_MQTT_KEEPALIVE,
    OPTION_TRIP_POLL_COOLDOWN,
    SOC_LEARNING_STORAGE_KEY,
    SOC_LEARNING_STORAGE_VERSION,
    has_hv_battery,
)
from .container import CardataContainerManager
from .coordinator import CardataCoordinator
from .debug import set_debug_enabled
from .device_flow import CardataAuthError
from .frontend_cards import async_setup_frontend_cards, async_unload_frontend_cards_if_last_entry
from .metadata import async_restore_vehicle_images, async_restore_vehicle_metadata
from .runtime import (
    CardataRuntimeData,
    async_settle_token_refresh,
    async_update_entry_data,
    async_watch_for_stop,
    cleanup_entry_lock,
    is_stopping,
)
from .services import async_register_services, async_unregister_services
from .stream import CardataStreamManager
from .telematics import async_telematic_poll_loop
from .utils import (
    get_externally_owned_vins,
    partition_restored_vins,
    redact_vin,
    redact_vins,
    validate_and_clamp_option,
)

_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
    Platform.DEVICE_TRACKER,
    Platform.IMAGE,
    Platform.BUTTON,
    Platform.NUMBER,
]


async def _async_cleanup_on_failure(
    hass: HomeAssistant,
    entry: ConfigEntry,
    refresh_task: asyncio.Task | None,
) -> None:
    """Clean up all tasks and resources on setup failure."""
    # Cancel refresh task with proper exception handling
    if refresh_task:
        refresh_task.cancel()
        with suppress(asyncio.CancelledError):
            await refresh_task

    # Clean up runtime data tasks if they were created
    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime:
        if runtime.bootstrap_task:
            runtime.bootstrap_task.cancel()
            with suppress(asyncio.CancelledError):
                await runtime.bootstrap_task

        if runtime.telematic_task:
            runtime.telematic_task.cancel()
            with suppress(asyncio.CancelledError):
                await runtime.telematic_task

        # Stop coordinator watchdog if started
        await runtime.coordinator.async_stop_watchdog()

        # Stop MQTT stream to prevent orphaned background thread
        runtime.stream.shut_down()
        try:
            await asyncio.wait_for(runtime.stream.async_stop(), timeout=10.0)
        except TimeoutError:
            _LOGGER.warning("MQTT stream stop timed out during cleanup")
        except Exception as err:
            _LOGGER.debug("Error stopping MQTT stream during cleanup: %s", err)

    hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)


def _make_options_listener(initial_options: dict):
    """Create an update listener that reloads only when options change."""
    prev_options = dict(initial_options)

    async def _listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
        nonlocal prev_options
        current = dict(entry.options) if entry.options else {}
        if current != prev_options:
            prev_options = current
            await hass.config_entries.async_reload(entry.entry_id)

    return _listener


async def async_setup_cardata(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up CarData from a config entry."""
    domain_data = hass.data.setdefault(DOMAIN, {})
    async_watch_for_stop(hass)

    # The unload of a reload that was cancelled ran to its end first
    if (caller := asyncio.current_task()) and caller.cancelling():
        raise asyncio.CancelledError

    _LOGGER.debug("Setting up Bmw Cardata Streamline entry %s", entry.entry_id)

    await async_setup_frontend_cards(hass)

    session: aiohttp.ClientSession | None = None
    refresh_task: asyncio.Task | None = None
    setup_succeeded = False

    try:
        session = aiohttp.ClientSession()
        # Prepare configuration
        data = entry.data
        options = dict(entry.options) if entry.options else {}

        # Validate and clamp mqtt_keepalive (10-300 seconds)
        mqtt_keepalive = validate_and_clamp_option(
            options.get(OPTION_MQTT_KEEPALIVE, MQTT_KEEPALIVE),
            min_val=10,
            max_val=300,
            default=MQTT_KEEPALIVE,
            option_name="mqtt_keepalive",
        )

        # Validate and clamp diagnostic_interval (10-3600 seconds)
        diagnostic_interval = validate_and_clamp_option(
            options.get(OPTION_DIAGNOSTIC_INTERVAL, DIAGNOSTIC_LOG_INTERVAL),
            min_val=10,
            max_val=3600,
            default=DIAGNOSTIC_LOG_INTERVAL,
            option_name="diagnostic_interval",
        )

        # The switch is process wide, so it is on while any entry asks for it.
        # Taking this entry's option alone let whichever entry set up last
        # override the others.
        debug_flag = any(
            DEBUG_LOG if (debug_option := other.options.get(OPTION_DEBUG_LOG)) is None else bool(debug_option)
            for other in hass.config_entries.async_entries(DOMAIN, include_disabled=False)
        )

        set_debug_enabled(debug_flag)

        # Validate required credentials
        client_id = data["client_id"]
        gcid = data.get("gcid")
        id_token = data.get("id_token")
        if not gcid or not id_token:
            raise ConfigEntryNotReady("Missing GCID or ID token")

        # Set up coordinator
        coordinator = CardataCoordinator(hass=hass, entry_id=entry.entry_id)
        coordinator.diagnostic_interval = diagnostic_interval
        coordinator.enable_magic_soc = bool(options.get(OPTION_ENABLE_MAGIC_SOC, False))
        coordinator.enable_charging_history = bool(options.get(OPTION_ENABLE_CHARGING_HISTORY, False))
        coordinator.enable_tyre_diagnosis = bool(options.get(OPTION_ENABLE_TYRE_DIAGNOSIS, False))

        # Store session start time for ghost cleanup
        # This prevents removing devices that existed before this HA restart
        coordinator.session_start_time = time.time()

        # Set up SOC learning storage
        soc_learning_store = soc_learning_store_for(hass, entry.entry_id)

        # Load SOC session data (v1 learned efficiency or v2 full session state)
        try:
            stored_learning = await soc_learning_store.async_load()
            if stored_learning and isinstance(stored_learning, dict):
                coordinator._soc_predictor.load_session_data(stored_learning)
                coordinator._magic_soc.load_session_data(stored_learning)
        except Exception as err:
            _LOGGER.warning("Failed to load SOC learning data: %s", err)

        # Set up persistence callback for learning updates
        async def _save_learning_data() -> None:
            """Save SOC session data to storage."""
            try:
                data_to_save = {
                    **coordinator._soc_predictor.get_session_data(),
                    **coordinator._magic_soc.get_session_data(),
                }
                await soc_learning_store.async_save(data_to_save)
                _LOGGER.debug("Saved SOC session data")
            except Exception as err:
                _LOGGER.warning("Failed to save SOC session data: %s", err)

        def _trigger_save() -> None:
            """Trigger async save from sync context."""
            hass.async_create_task(_save_learning_data())

        def _trigger_save_and_dispatch(*args) -> None:
            """Trigger async save and dispatch efficiency signal for sensor updates."""
            hass.async_create_task(_save_learning_data())
            coordinator._safe_dispatcher_send(coordinator.signal_efficiency_learning, *args)

        coordinator._soc_predictor.set_learning_callback(_trigger_save_and_dispatch)
        coordinator._soc_predictor.set_save_callback(_trigger_save)
        coordinator._magic_soc.set_learning_callback(_trigger_save)

        # Restore stored vehicle metadata.
        # last_telematic_api_at is deliberately not restored here: it feeds the
        # "Last Telematics API Call" sensor and must only ever hold the time of a
        # successful fetch, while the stored last_telematic_poll also records
        # failed and rate limited attempts. The sensor restores its own state.
        await async_restore_vehicle_metadata(hass, entry, coordinator)
        coordinator.restore_poll_times(entry.data.get(LAST_POLL_BY_VIN_KEY))

        # CRITICAL FIX: Pre-populate coordinator.names from restored device_metadata
        # Entities check coordinator.names for the vehicle name prefix, so we must
        # populate it BEFORE the MQTT stream starts and entities are created
        for vin, metadata in coordinator.device_metadata.items():
            if metadata and not coordinator.names.get(vin):
                # Extract the name that was restored from metadata
                vehicle_name = metadata.get("name")
                if vehicle_name:
                    coordinator.names[vin] = vehicle_name
                    _LOGGER.debug(
                        "Pre-populated coordinator.names for VIN %s with %s from restored metadata",
                        redact_vin(vin),
                        vehicle_name,
                    )

        # Restore allowed VINs from entry data (already deduplicated by bootstrap)
        # This prevents VIN duplication across config entries on restart
        # Note: We check for None explicitly to distinguish "not set" from "empty list"
        # An empty list means all VINs were deduplicated to other entries (valid state)
        stored_allowed_vins = data.get(ALLOWED_VINS_KEY)
        if stored_allowed_vins is not None and isinstance(stored_allowed_vins, list):
            coordinator._allowed_vins.update(stored_allowed_vins)
            coordinator._allowed_vins_initialized = True
            _LOGGER.debug(
                "Restored %d allowed VIN(s) from entry data for entry %s",
                len(stored_allowed_vins),
                entry.entry_id,
            )

            # Reconcile restored metadata VINs against the allowed list. Metadata VINs
            # missing from the allowed list are either duplicates owned by another
            # config entry (remove them - existing cross-entry dedup behavior) or
            # orphans owned by nobody, e.g. a non-PRIMARY mapped vehicle that was
            # dynamically claimed from MQTT but whose claim predates persistence.
            # Orphans are adopted instead of destroyed; blindly removing them evicted
            # the vehicle's device and entities on every restart (issue #402).
            # Ownership must consider the PERSISTED allowed lists of other entries
            # too, because entry load order at startup is nondeterministic.
            from homeassistant.helpers import device_registry as dr

            device_registry = dr.async_get(hass)
            externally_owned = get_externally_owned_vins(hass, exclude_entry_id=entry.entry_id)
            vins_to_remove, vins_to_adopt = partition_restored_vins(
                list(coordinator.device_metadata.keys()),
                coordinator._allowed_vins,
                externally_owned,
            )
            # Look the devices up through this entry rather than by identifier:
            # async_get_device_by_identifier only exists from HA 2026.8, and
            # before that a device can belong to several entries at once.
            own_devices = {
                identifier[1]: device
                for device in dr.async_entries_for_config_entry(device_registry, entry.entry_id)
                for identifier in device.identifiers
                if identifier[0] == DOMAIN
            }
            for vin in vins_to_remove:
                coordinator.device_metadata.pop(vin, None)
                coordinator.names.pop(vin, None)
                # Also remove device from registry IF it belongs to this entry
                # (was created by async_restore_vehicle_metadata for this entry)
                device = own_devices.get(vin)
                if device:
                    device_registry.async_remove_device(device.id)
                    _LOGGER.info(
                        "Removed device for VIN %s (owned by another config entry)",
                        redact_vin(vin),
                    )
                else:
                    _LOGGER.debug(
                        "Removed VIN %s from coordinator (owned by another config entry)",
                        redact_vin(vin),
                    )
            if vins_to_adopt:
                coordinator._allowed_vins.update(vins_to_adopt)
                for vin in vins_to_adopt:
                    _LOGGER.info(
                        "Adopting VIN %s into allowed list (present in this entry's metadata, "
                        "not owned by any other entry)",
                        redact_vin(vin),
                    )
                await async_update_entry_data(hass, entry, {ALLOWED_VINS_KEY: sorted(coordinator._allowed_vins)})
        else:
            _LOGGER.warning(
                "No allowed VINs key in entry data for entry %s - will force bootstrap to run",
                entry.entry_id,
            )

        # Check if metadata is already available from restoration
        has_metadata = bool(coordinator.names)
        redacted_names = redact_vins(coordinator.names.keys()) if has_metadata else "empty"
        _LOGGER.debug(
            "Metadata restored for entry %s: %s (names: %s)",
            entry.entry_id,
            "yes" if has_metadata else "no",
            redacted_names,
        )

        # Set up container manager
        container_manager: CardataContainerManager | None = CardataContainerManager(
            session=session,
            entry_id=entry.entry_id,
            initial_container_id=data.get("hv_container_id"),
        )

        # Set up stream manager
        async def handle_stream_error_callback(reason: str) -> None:
            await handle_stream_error(hass, entry, reason)

        # Check for custom MQTT broker configuration
        options = dict(entry.options)
        custom_mqtt_enabled = options.get(OPTION_CUSTOM_MQTT_ENABLED, False)

        if custom_mqtt_enabled:
            mqtt_host = options.get(OPTION_CUSTOM_MQTT_HOST, "")
            mqtt_port = options.get(OPTION_CUSTOM_MQTT_PORT, DEFAULT_CUSTOM_MQTT_PORT)
        else:
            mqtt_host = data.get("mqtt_host", DEFAULT_STREAM_HOST)
            mqtt_port = data.get("mqtt_port", DEFAULT_STREAM_PORT)

        manager = CardataStreamManager(
            hass=hass,
            client_id=client_id,
            gcid=gcid,
            id_token=id_token,
            host=mqtt_host,
            port=mqtt_port,
            keepalive=mqtt_keepalive,
            error_callback=handle_stream_error_callback,
            entry_id=entry.entry_id,
            custom_broker=custom_mqtt_enabled,
            custom_mqtt_username=options.get(OPTION_CUSTOM_MQTT_USERNAME),
            custom_mqtt_password=options.get(OPTION_CUSTOM_MQTT_PASSWORD),
            custom_mqtt_tls=options.get(OPTION_CUSTOM_MQTT_TLS, "off"),
            custom_mqtt_topic_prefix=options.get(OPTION_CUSTOM_MQTT_TOPIC_PREFIX, DEFAULT_CUSTOM_MQTT_TOPIC_PREFIX),
        )
        manager.set_message_callback(coordinator.async_handle_message)
        manager.set_status_callback(coordinator.async_handle_connection_event)

        # Restore circuit breaker state from previous session
        circuit_breaker_state = data.get("circuit_breaker_state")
        if circuit_breaker_state:
            manager.restore_circuit_breaker_state(circuit_breaker_state)

        # CRITICAL: Prevent MQTT from auto-starting during token refresh
        # Set a flag that we'll clear after bootstrap completes
        manager._bootstrap_in_progress = True

        # Home Assistant does not wait for tasks already running when it stops.
        async def _async_settle_refresh_on_stop(_event: Event) -> None:
            await async_settle_token_refresh(entry.entry_id)

        entry.async_on_unload(hass.bus.async_listen(EVENT_HOMEASSISTANT_STOP, _async_settle_refresh_on_stop))

        # Attempt initial token refresh, unless the stored token is new enough
        # to last until the refresh loop has its first turn. An automation that
        # keeps reloading the entry would take a new one from BMW every time.
        refreshed_token = not is_token_expired(entry, DEFAULT_REFRESH_INTERVAL + TOKEN_EXPIRY_BUFFER_SECONDS)[0]
        try:
            if not refreshed_token:
                await refresh_tokens_for_entry(entry, session, manager, container_manager)
                refreshed_token = True
        except CardataAuthError as err:
            # BMW refused the refresh. While the stored token is still valid the
            # entry runs on it, and a later refusal reaches the runtime's own
            # handling. Once that one has expired too there is nothing left to
            # try, so ask for a new authorization now. Only for a refusal: a
            # rate limit or a reply that is not JSON says nothing about the
            # refresh token, and a reauth would end the setup retries. A custom
            # broker does not need the token, so its stream still starts and the
            # refresh loop asks for the reauth instead.
            if err.status in (400, 401, 403) and is_token_expired(entry)[0] and not custom_mqtt_enabled:
                raise ConfigEntryAuthFailed(f"BMW refused the token refresh: {err}") from err
            _LOGGER.warning(
                "Initial token refresh failed for entry %s: %s; continuing with stored token",
                entry.entry_id,
                err,
            )
        except (TimeoutError, aiohttp.ClientError) as err:
            _LOGGER.warning(
                "Initial token refresh failed for entry %s: %s; continuing with stored token",
                entry.entry_id,
                err,
            )
        except Exception as err:
            raise ConfigEntryNotReady(f"Initial token refresh failed: {err}") from err

        # Ensure HV container if token refresh didn't succeed, or once after an
        # update changed the descriptor list (no API call when it matches).
        if container_manager and (not refreshed_token or container_signature_outdated(entry.data)):
            container_ready = await async_ensure_container_for_entry(entry, hass, container_manager)
            if not container_ready and not container_manager.container_id:
                _LOGGER.error(
                    "No HV container available for entry %s; "
                    "telematic data polling will be unavailable until container is created",
                    entry.entry_id,
                )

        # MQTT auto-start is now prevented by _bootstrap_in_progress flag
        # We'll explicitly start it after bootstrap completes

        # Create runtime data FIRST (before refresh task so the task can read it)
        runtime_data = CardataRuntimeData(
            stream=manager,
            refresh_task=None,
            session=session,
            coordinator=coordinator,
            container_manager=container_manager,
            bootstrap_task=None,
            telematic_task=None,
            reauth_in_progress=False,
            reauth_flow_id=None,
        )
        runtime_data.soc_store = soc_learning_store
        runtime_data.enable_trip_poll = bool(options.get(OPTION_ENABLE_TRIP_POLL, True))
        cooldown_min = options.get(OPTION_TRIP_POLL_COOLDOWN, DEFAULT_TRIP_POLL_COOLDOWN_MINUTES)
        runtime_data.trip_poll_cooldown_seconds = max(1, int(cooldown_min)) * 60
        hass.data[DOMAIN][entry.entry_id] = runtime_data

        # Home Assistant does not unload config entries when it stops, so the
        # save in async_unload_cardata never runs then. Without this, whatever
        # changed since the last periodic save, up to about 5 minutes of a
        # charging session, is lost on every restart.
        async def _async_save_soc_on_stop(_event: Event) -> None:
            await _async_save_soc_sessions(runtime_data)

        entry.async_on_unload(hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, _async_save_soc_on_stop))

        # Now create refresh loop (runtime is stored, task can read it after first sleep)
        refresh_task = hass.loop.create_task(async_token_refresh_loop(hass, entry.entry_id))
        runtime_data.refresh_task = refresh_task

        # Register services if not already done
        if not domain_data.get("_service_registered"):
            async_register_services(hass)
            domain_data["_service_registered"] = True

        # Start bootstrap FIRST (before MQTT and before setting up platforms)
        # This ensures we fetch vehicle metadata before any entities are created
        # Also force bootstrap if allowed_vins key is missing (metadata corruption/loss)
        # Note: We check for key existence, not emptiness - an empty list means all VINs
        # were deduplicated to other entries, which is a valid state that doesn't need bootstrap
        has_allowed_vins_key = data.get(ALLOWED_VINS_KEY) is not None
        should_bootstrap = not data.get(BOOTSTRAP_COMPLETE) or not has_allowed_vins_key
        bootstrap_error: str | None = None
        bootstrap_completed = False
        if should_bootstrap:
            _LOGGER.debug("Starting bootstrap to fetch vehicle metadata before creating entities")

            runtime_data.bootstrap_task = hass.loop.create_task(async_run_bootstrap(hass, entry))

            # Wait for bootstrap task to FULLY complete (including async_seed_telematic_data)
            # This ensures coordinator.names is populated AND telematic data is seeded
            # before we set up platforms (which create entities)
            # asyncio.wait, unlike wait_for, leaves the task running on timeout.
            done, _ = await asyncio.wait({runtime_data.bootstrap_task}, timeout=30.0)
            if not done:
                # Cancelling it would leave the cars named by VIN for the whole
                # session and the bootstrap to run again on every restart.
                # Finished in the background, it stores the metadata, marks
                # itself complete and names the devices through the usual
                # signals. Unload cancels it if it is still running then.
                _LOGGER.warning(
                    "Bootstrap did not complete within 30 seconds; it carries on in the background "
                    "and devices will update their names when the metadata arrives."
                )
                # It logs its own failure; collect the result so asyncio does not.
                runtime_data.bootstrap_task.add_done_callback(lambda task: task.cancelled() or task.exception())
            else:
                try:
                    runtime_data.bootstrap_task.result()
                    bootstrap_completed = True
                    _LOGGER.debug("Bootstrap completed successfully")
                except Exception as err:
                    _LOGGER.warning("Bootstrap failed: %s", err)
                    bootstrap_error = str(err)
                    runtime_data.bootstrap_task = None

        # Check if we have vehicle names after bootstrap attempt
        # If bootstrap was required and explicitly failed, abort setup
        if should_bootstrap and bootstrap_error:
            error_message = bootstrap_error
            # Create a persistent notification in the UI for visibility
            await hass.services.async_call(
                "persistent_notification",
                "create",
                {
                    "title": "BMW CarData Setup Failed",
                    "message": f"Bootstrap failed to retrieve vehicle metadata: {error_message}.",
                    "notification_id": _bootstrap_failed_notification_id(entry),
                },
            )
            raise ConfigEntryNotReady(f"Bootstrap failed to retrieve vehicle metadata: {error_message}. ")
        # If bootstrap completed but produced no names, continue with VIN placeholders
        if should_bootstrap and bootstrap_completed and not coordinator.names:
            _LOGGER.warning("Bootstrap completed without vehicle names; continuing setup with VIN placeholders.")
        # NOW clear the bootstrap flag and signal completion event
        # This ensures MQTT doesn't create entities before we have vehicle names
        # IMPORTANT: Set event FIRST, then clear flag - ensures waiters unblock
        # before other code sees the flag cleared (avoids inconsistent state)
        manager._bootstrap_complete_event.set()
        manager._bootstrap_in_progress = False

        if manager.client is None:
            try:
                _LOGGER.debug("Starting MQTT connection after bootstrap")
                await manager.async_start()
            except Exception as err:
                # Setup goes on without the stream: polling works without it,
                # and failing here would drop the runtime the refusal handling
                # needs to tell a token BMW refuses from a stream another client
                # holds. Anything short of a refusal goes to the reconnect chain.
                _LOGGER.warning(
                    "Unable to connect to BMW MQTT for entry %s: %s; continuing without the stream for now",
                    entry.entry_id,
                    err,
                )
                stream_reconnect.recover_failed_start(manager)

        # Start coordinator watchdog
        await coordinator.async_start_watchdog()

        # Restore vehicle images from disk before platform setup (only after bootstrap)
        # This ensures images fetched during bootstrap are properly loaded into metadata
        # (bootstrap saves images but the dispatcher signal may not reach the image platform yet)
        # Note: On restart, async_restore_vehicle_metadata already calls this
        if bootstrap_completed:
            await async_restore_vehicle_images(hass, entry, coordinator)

        # NOW set up platforms - coordinator.names should be populated        # Forward setup to platforms
        # If metadata was restored or fetched by bootstrap, coordinator.names will have car names
        # If not (timeout), entities will be created with VINs temporarily and updated later
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

        # Create Magic SOC entities for eligible BEV VINs
        # Must run AFTER platform setup so coordinator.data is populated (entity restore)
        # and the sensor platform's ensure_entity callback is registered
        if coordinator.enable_magic_soc and coordinator._create_sensor_callback:
            for vin, vehicle_state in list(coordinator.data.items()):
                has_battery = has_hv_battery(vehicle_state)
                has_fuel = DESC_REMAINING_FUEL in vehicle_state or DESC_FUEL_LEVEL in vehicle_state
                is_phev = has_fuel and not coordinator._is_metadata_bev(vin)
                if has_battery and not is_phev and MAGIC_SOC_DESCRIPTOR not in vehicle_state:
                    coordinator._create_sensor_callback(vin, MAGIC_SOC_DESCRIPTOR)
                    if coordinator._create_consumption_reset_callback:
                        coordinator._create_consumption_reset_callback(vin)
                    _LOGGER.info("Magic SOC entity created for VIN %s", redact_vin(vin))

        # Start telematic polling loop
        runtime_data.telematic_task = hass.loop.create_task(async_telematic_poll_loop(hass, entry.entry_id))

        # Schedule ghost device cleanup to run after MQTT has had time to populate telemetry
        # This runs on BOTH initial setup and restart to remove ghost devices
        # The cleanup function has age checks to prevent removing legitimately new devices

        async def _delayed_cleanup():
            """Run ghost device cleanup after 10 minutes."""
            from homeassistant.helpers import device_registry as dr

            from .metadata import async_cleanup_ghost_devices

            await asyncio.sleep(600)  # Wait 10 minutes for MQTT telemetry to populate

            device_registry = dr.async_get(hass)
            _LOGGER.debug("Running scheduled ghost device cleanup for entry %s", entry.entry_id)

            try:
                await async_cleanup_ghost_devices(hass, entry, coordinator, device_registry)
            except Exception as err:
                _LOGGER.warning("Scheduled ghost device cleanup failed for entry %s: %s", entry.entry_id, err)

        # Create background task and register for cleanup on unload
        # Use async_create_background_task so HA bootstrap doesn't wait for this 10-minute task
        cleanup_task = hass.async_create_background_task(
            _delayed_cleanup(),
            name=f"{DOMAIN}_ghost_cleanup_{entry.entry_id}",
        )

        def _cancel_cleanup() -> None:
            if not cleanup_task.done():
                cleanup_task.cancel()

        entry.async_on_unload(_cancel_cleanup)

        # Reload integration when options change (Magic SOC toggle, debug, keepalive, etc.)
        entry.async_on_unload(entry.add_update_listener(_make_options_listener(options)))

        # A retry that got through leaves the notice of the failed one behind.
        persistent_notification.async_dismiss(hass, _bootstrap_failed_notification_id(entry))

        setup_succeeded = True
        return True

    except (ConfigEntryNotReady, ConfigEntryAuthFailed):
        # Expected exceptions for setup retries and reauth - re-raise without extra logging
        raise

    except (TimeoutError, aiohttp.ClientError) as err:
        # Network/timeout errors - expected during connectivity issues
        _LOGGER.warning("Setup failed due to network error: %s", err)
        raise ConfigEntryNotReady(f"Network error during setup: {err}") from err

    except Exception as err:
        # Unexpected errors - log with full traceback for debugging
        _LOGGER.exception("Setup failed with unexpected error: %s", err)
        raise

    finally:
        # Cleanup on any failure path
        if not setup_succeeded:
            await _async_cleanup_on_failure(hass, entry, refresh_task)
            await async_settle_token_refresh(entry.entry_id)
            if session and not session.closed:
                await session.close()


def _bootstrap_failed_notification_id(entry: ConfigEntry) -> str:
    return f"{DOMAIN}_{entry.entry_id}_bootstrap_failed"


class _SocLearningStore(Store):
    """The SOC learning store, which still opens what older releases wrote."""

    async def _async_migrate_func(self, old_major_version: int, old_minor_version: int, old_data: Any) -> Any:
        # Version 1, written by 4.7.0 to 4.7.4, held only the learned efficiency
        # per VIN. The loader still reads that layout, so it is taken as it is;
        # without this Home Assistant refuses the file and the next save
        # replaces it with an empty one.
        return old_data


def soc_learning_store_for(hass: HomeAssistant, entry_id: str) -> Store:
    """Return the store that keeps an entry's SOC sessions and learning."""
    return _SocLearningStore(hass, SOC_LEARNING_STORAGE_VERSION, f"{SOC_LEARNING_STORAGE_KEY}.{entry_id}")


async def async_cleanup_if_last_entry(hass: HomeAssistant) -> None:
    """Remove the services and the card resource once no entry is loaded.

    Runs on unload, and when an entry is removed: Home Assistant removes an
    entry that is waiting to retry its setup without unloading it, and
    setup registers both before it can fail.
    """
    domain_data = hass.data.get(DOMAIN)
    if domain_data is None:
        return
    if any(not key.startswith("_") for key in domain_data):
        return
    # An entry still setting up has not stored its runtime yet; taking the
    # services and the domain data from under it would fail that setup.
    if any(other.state is ConfigEntryState.SETUP_IN_PROGRESS for other in hass.config_entries.async_entries(DOMAIN)):
        return
    async_unregister_services(hass)
    await async_unload_frontend_cards_if_last_entry(hass)
    hass.data.pop(DOMAIN, None)


async def _async_save_soc_sessions(data: CardataRuntimeData) -> None:
    """Save the charging and driving SOC sessions."""
    if data.soc_store is None:
        return
    try:
        session_data = {
            **data.coordinator._soc_predictor.get_session_data(),
            **data.coordinator._magic_soc.get_session_data(),
        }
        await data.soc_store.async_save(session_data)
    except Exception as err:
        _LOGGER.warning("Failed to save SOC session data on shutdown: %s", err)


async def _cancel_task_with_timeout(task: asyncio.Task, name: str, timeout: float = 5.0) -> None:
    """Cancel an asyncio task and wait for it to finish, with timeout protection."""
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout=timeout)
    except asyncio.CancelledError:
        pass
    except TimeoutError:
        _LOGGER.warning("%s task did not cancel within timeout (%.0fs). Proceeding with unload anyway.", name, timeout)
    except Exception as err:
        _LOGGER.error("Error stopping %s task: %s", name, err)


async def async_unload_cardata(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry, to the end even when the caller is cancelled.

    Home Assistant cannot recover an entry whose unload was cut short, only a
    restart does. The setup that would follow looks for the cancellation. A stop
    does not wait.
    """
    unload = hass.loop.create_task(_async_unload(hass, entry), name=f"{DOMAIN}_unload_{entry.entry_id}")
    noticed = False
    while not unload.done():
        try:
            await asyncio.wait([unload])
        except asyncio.CancelledError:
            if is_stopping(hass):
                raise
            if not noticed:
                noticed = True
                _LOGGER.debug("Unload of entry %s was cancelled; finishing it first", entry.entry_id)
    return unload.result()


async def _async_unload(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Take down what the setup of an entry started."""
    domain_data = hass.data.get(DOMAIN)
    if not domain_data or entry.entry_id not in domain_data:
        # Still clean up the lock even if no runtime data
        cleanup_entry_lock(entry.entry_id)
        return True

    data: CardataRuntimeData = domain_data.pop(entry.entry_id)

    # Stop the stream first: a message arriving while the rest is torn down
    # would arm timers again, send signals and create entities on platforms
    # that are on their way out.
    # The refresh loop goes before the stop, which would otherwise wait for a
    # reconnect of its in progress; a connect it leaves running in the
    # executor sees the shut down and drops its client.
    data.stream.shut_down()
    if data.refresh_task:
        await _cancel_task_with_timeout(data.refresh_task, "Refresh")
    try:
        await asyncio.wait_for(data.stream.async_stop(), timeout=10.0)
    except TimeoutError:
        _LOGGER.warning("MQTT stream stop timed out after 10 seconds. Proceeding with unload anyway.")
    except Exception as err:
        _LOGGER.error("Error stopping MQTT stream: %s", err)

    # Stop coordinator
    await data.coordinator.async_stop_watchdog()

    await _async_save_soc_sessions(data)

    # Unload platforms
    await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    # Cancel tasks with timeout protection
    for task, name in [
        (data.refresh_task, "Refresh"),
        (data.bootstrap_task, "Bootstrap"),
        (data.telematic_task, "Telematic"),
    ]:
        if task:
            await _cancel_task_with_timeout(task, name)

    await async_settle_token_refresh(entry.entry_id)
    try:
        await data.session.close()
    except Exception as err:
        _LOGGER.error("Error closing aiohttp session: %s", err)

    await async_cleanup_if_last_entry(hass)

    cleanup_entry_lock(entry.entry_id)

    return True

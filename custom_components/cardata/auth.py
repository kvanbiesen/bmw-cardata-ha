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

"""Token refresh and reauth handling."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

import aiohttp
from homeassistant.components import persistent_notification
from homeassistant.config_entries import SOURCE_REAUTH, ConfigEntry
from homeassistant.core import HomeAssistant

from . import stream_reconnect
from .const import (
    DEFAULT_REFRESH_INTERVAL,
    DOMAIN,
    ERR_TOKEN_REFRESH_IN_PROGRESS,
    HV_BATTERY_DESCRIPTORS,
    HV_CONTAINER_CREATE_FAILED_KEY,
    HV_CONTAINER_CREATE_RETRY_SECONDS,
    LOCK_ACQUIRE_TIMEOUT,
)
from .container import CardataContainerManager
from .device_flow import CardataAuthError, refresh_tokens
from .runtime import CardataRuntimeData, async_run_token_refresh, async_update_entry_data, is_stopping
from .stream import CardataStreamManager

_LOGGER = logging.getLogger(__name__)

# Refresh token if it expires within this many seconds
TOKEN_EXPIRY_BUFFER_SECONDS = 300  # 5 minutes


def is_token_expired(entry: ConfigEntry, buffer_seconds: int = TOKEN_EXPIRY_BUFFER_SECONDS) -> tuple[bool, int | None]:
    """Check if the access token is expired or about to expire.

    Args:
        entry: Config entry containing token data
        buffer_seconds: Consider token expired if it expires within this many seconds

    Returns:
        Tuple of (is_expired, seconds_until_expiry or None if unknown)
    """
    data = entry.data
    expires_in = data.get("expires_in")
    received_at = data.get("received_at")

    # If we don't have expiry info, assume token might be expired
    if expires_in is None or received_at is None:
        _LOGGER.debug("Token expiry info not available, assuming refresh needed")
        return True, None

    try:
        expires_in = int(expires_in)
        received_at = float(received_at)
    except (TypeError, ValueError):
        _LOGGER.debug("Invalid token expiry data, assuming refresh needed")
        return True, None

    # Calculate when the token expires
    expiry_time = received_at + expires_in
    now = time.time()
    seconds_until_expiry = int(expiry_time - now)

    # Token is expired or will expire within buffer
    if seconds_until_expiry <= buffer_seconds:
        _LOGGER.debug(
            "Token expires in %d seconds (buffer: %d), refresh needed",
            seconds_until_expiry,
            buffer_seconds,
        )
        return True, seconds_until_expiry

    return False, seconds_until_expiry


async def async_ensure_valid_token(
    entry: ConfigEntry,
    session: aiohttp.ClientSession,
    manager: CardataStreamManager,
    container_manager: CardataContainerManager | None = None,
    buffer_seconds: int = TOKEN_EXPIRY_BUFFER_SECONDS,
) -> bool:
    """Ensure the access token is valid, refreshing if necessary.

    This function checks token expiry proactively and only refreshes when needed,
    avoiding unnecessary API calls and quota usage.

    Args:
        entry: Config entry
        session: aiohttp session
        manager: Stream manager
        container_manager: Optional container manager
        buffer_seconds: Refresh if token expires within this many seconds

    Returns:
        True if token is valid (or was successfully refreshed), False on failure

    Raises:
        TimeoutError, aiohttp.ClientError: the refresh could not reach BMW
    """
    expired, seconds_left = is_token_expired(entry, buffer_seconds)

    if not expired:
        if seconds_left is not None:
            _LOGGER.debug("Token still valid for %d seconds, skipping refresh", seconds_left)
        return True

    # Token is expired or about to expire, refresh it
    _LOGGER.debug("Proactively refreshing token (expires in %s seconds)", seconds_left)
    try:
        await refresh_tokens_for_entry(entry, session, manager, container_manager)
        _LOGGER.debug("Token refreshed successfully")
        return True
    except CardataAuthError as err:
        _LOGGER.warning("Proactive token refresh failed: %s", err)
        return False
    except (TimeoutError, aiohttp.ClientError):
        raise
    except Exception as err:
        _LOGGER.exception("Unexpected error during proactive token refresh: %s", err)
        return False


async def refresh_tokens_for_entry(
    entry: ConfigEntry,
    session: aiohttp.ClientSession,
    manager: CardataStreamManager,
    container_manager: CardataContainerManager | None = None,
    buffer_seconds: int = TOKEN_EXPIRY_BUFFER_SECONDS,
    force: bool = False,
) -> None:
    """Refresh tokens and update entry data.

    Set force when the tokens have been rejected by BMW. The local expiry
    data only says when we expect the token to die, it does not say whether
    BMW still accepts it, so the expiry check has to be skipped in that case.

    CRITICAL: This function ONLY handles token refresh.
    Container management is handled separately to avoid API hammering.
    Creating containers during token refresh causes excessive API calls!
    """
    hass = manager.hass

    # get runtime to access the token refresh lock
    runtime: CardataRuntimeData | None = hass.data.get(DOMAIN, {}).get(entry.entry_id)

    # if runtime exists and has a lock, we"ll use it
    if runtime and runtime.token_refresh_lock:
        lock = runtime.token_refresh_lock

        # Acquire lock with timeout
        try:
            await asyncio.wait_for(lock.acquire(), timeout=30.0)
        except TimeoutError:
            _LOGGER.debug("Token Refresh lock timeout for entry %s; another refresh in progress", entry.entry_id)
            raise CardataAuthError(ERR_TOKEN_REFRESH_IN_PROGRESS) from None

        # Lock is now acquired - use try/finally immediately to ensure release
        try:
            # double check if token still needs refresh
            if not force:
                expired, seconds_left = is_token_expired(entry, buffer_seconds)
                if not expired:
                    _LOGGER.debug("Token does not need a refresh yet; skipping (valid for %s seconds)", seconds_left)
                    return
            # The session may have been replaced while this waited for the lock
            await _do_token_refresh(entry, runtime.session, manager, container_manager, hass)
        finally:
            lock.release()
    else:
        # no lock available( should not happen but run as fallback )
        _LOGGER.debug("No token refresh lock available; proceeding without lock")
        await _do_token_refresh(entry, session, manager, container_manager, hass)


async def _do_token_refresh(
    entry: ConfigEntry,
    session: aiohttp.ClientSession,
    manager: CardataStreamManager,
    container_manager: CardataContainerManager | None,
    hass: HomeAssistant,
) -> None:
    """Refresh the tokens in a task that outlives the caller."""
    # The stop or the unload only waits for a refresh that had already started
    if is_stopping(hass) or manager._shut_down:
        raise TimeoutError("Token refresh not started: shutting down")
    await async_run_token_refresh(
        hass,
        entry.entry_id,
        lambda: _refresh_and_store(entry, session, manager, container_manager, hass),
    )


async def _refresh_and_store(
    entry: ConfigEntry,
    session: aiohttp.ClientSession,
    manager: CardataStreamManager,
    container_manager: CardataContainerManager | None,
    hass: HomeAssistant,
) -> None:
    """Internal function to perform the actual token refresh."""
    data = dict(entry.data)
    refresh_token = data.get("refresh_token")
    client_id = data.get("client_id")

    if not refresh_token or not client_id:
        raise CardataAuthError("Missing credentials for refresh")

    from .const import DEFAULT_SCOPE

    requested_scope = data.get("scope") or DEFAULT_SCOPE

    token_data = await refresh_tokens(
        session,
        client_id=client_id,
        refresh_token=refresh_token,
        scope=requested_scope,
    )

    new_id_token = token_data.get("id_token")
    if not new_id_token:
        raise CardataAuthError("Token refresh response did not include id_token")

    new_access_token = token_data.get("access_token")
    if not new_access_token:
        raise CardataAuthError("Token refresh response did not include access_token")

    if entry.data.get("refresh_token") != refresh_token:
        _LOGGER.debug("Entry %s was authorized again during the refresh; keeping those tokens", entry.entry_id)
        return

    token_updates = {
        "access_token": new_access_token,
        "refresh_token": token_data.get("refresh_token", refresh_token),
        "id_token": new_id_token,
        "expires_in": token_data.get("expires_in"),
        "scope": token_data.get("scope", data.get("scope")),
        "token_type": token_data.get("token_type", data.get("token_type")),
        "received_at": time.time(),
    }

    # Sync existing container ID to manager (NO creation!)
    if container_manager:
        hv_container_id = data.get("hv_container_id")
        if hv_container_id:
            container_manager.sync_from_entry(hv_container_id)
            _LOGGER.debug("Synced existing container %s to manager", hv_container_id)

    await async_update_entry_data(hass, entry, token_updates)
    # Update credentials in memory only — callers handle reconnection.
    # Using set_credentials avoids acquiring _credential_lock and _connect_lock,
    # which would deadlock when called from _async_reconnect (holds _connect_lock)
    # or cause AB-BA deadlocks with refresh_loop vs _async_reconnect.
    manager.set_credentials(
        gcid=data.get("gcid"),
        id_token=new_id_token,
    )

    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime:
        runtime.reauth_pending = False


def _report_connection_conflict(
    hass: HomeAssistant,
    runtime: CardataRuntimeData,
    entry: ConfigEntry,
    notification_id: str,
) -> None:
    """Tell the user their credentials are fine and the stream slot is not.

    BMW just issued these tokens and then refused the stream with them, so
    another client is holding the one connection the account gets, or this
    client was never granted the streaming scope. Reauthorising helps with
    the second case only, so say so instead of demanding it.
    """
    runtime.connection_conflict = True
    runtime.reauth_pending = False
    _LOGGER.error(
        "BMW refused the data stream for entry %s with tokens it had just issued, so the "
        "credentials are not the problem. BMW allows one stream connection per account: "
        "disconnect whatever else is using it, or feed this integration from your own MQTT "
        "broker. If nothing else is connected, the client ID may be missing the "
        "cardata:streaming:read scope, which needs a new device authorization.",
        entry.entry_id,
    )
    persistent_notification.async_create(
        hass,
        "BMW refused the data stream using tokens it had just issued, so your credentials "
        "are not the problem.\n\n"
        "BMW only allows one stream connection per account. Disconnect whatever else is "
        "using it (a second Home Assistant, evcc, or an MQTT bridge), or point this "
        "integration at your own broker via Configure > MQTT Broker.\n\n"
        "If nothing else is connected, your client ID may be missing the "
        "cardata:streaming:read scope. In that case use Configure > Start Device "
        "Authorization Again.",
        title="Bmw Cardata",
        notification_id=notification_id,
    )


async def handle_stream_error(
    hass: HomeAssistant,
    entry: ConfigEntry,
    reason: str,
    *,
    from_api: bool = False,
) -> None:
    """Handle stream connection errors, managing reauth flow.

    from_api marks a token the REST API refused, which says nothing about
    another client holding the stream and always takes the refresh path.
    """
    # Check if runtime data exists (entry might be unloading or not yet set up)
    domain_data = hass.data.get(DOMAIN, {})
    runtime: CardataRuntimeData | None = domain_data.get(entry.entry_id)
    if runtime is None:
        _LOGGER.debug(
            "Cannot handle stream error for entry %s: runtime data not found (entry may be unloading)",
            entry.entry_id,
        )
        return

    notification_id = f"{DOMAIN}_reauth_{entry.entry_id}"

    if reason == "unauthorized":
        if runtime.reauth_in_progress:
            _LOGGER.debug(
                "Ignoring duplicate unauthorized notification for entry %s",
                entry.entry_id,
            )
            return

        # Prevent concurrent handling: refresh_tokens_for_entry yields to
        # the event loop, which could allow a second call to enter before
        # reauth_in_progress is set. The flag is cleared in the finally block.
        if runtime._handling_unauthorized:
            _LOGGER.debug(
                "Unauthorized handling already in progress for entry %s",
                entry.entry_id,
            )
            return
        runtime._handling_unauthorized = True

        try:
            now = time.time()

            if runtime.connection_conflict and not from_api:
                # Already diagnosed as something other than our credentials, so
                # a refresh would not change BMW's answer. Keep reconnecting
                # anyway: getting in is the only way we learn the connection
                # has been freed, and nothing else would clear the verdict.
                # Through the reconnect chain, which backs off and may already
                # be running: every refusal reaches this handler, and a start
                # of its own beside the chain's would double the attempts.
                _LOGGER.debug(
                    "Stream still refused for entry %s with credentials BMW accepts; retrying without a refresh",
                    entry.entry_id,
                )
                stream_reconnect.restart_refused_stream(runtime.stream)
                return

            if runtime.reauth_pending:
                _LOGGER.debug(
                    "Reauth pending for entry %s after failed refresh; starting flow",
                    entry.entry_id,
                )
            elif now - runtime.last_refresh_attempt >= 30:
                runtime.last_refresh_attempt = now
                try:
                    _LOGGER.debug("Attempting token refresh after auth failure")

                    # BMW refused the credentials we hold, so refresh them even
                    # when they still look valid here. Without force the refresh
                    # is skipped for the whole 45 minutes between two proactive
                    # refreshes and we reconnect with the same rejected token.
                    await refresh_tokens_for_entry(
                        entry,
                        runtime.session,
                        runtime.stream,
                        runtime.container_manager,
                        force=True,
                    )

                    # Success! Reset the unauthorized flags
                    if runtime and runtime.reauth_in_progress:
                        runtime.unauthorized_protection.reset()

                    runtime.reauth_in_progress = False
                    runtime.last_reauth_attempt = 0.0
                    runtime.reauth_pending = False
                    runtime.last_refresh_success = now
                    _LOGGER.info("BMW credentials refreshed successfully after auth failure")

                    # Reconnect MQTT with the new credentials
                    try:
                        await runtime.stream.async_start()
                    except Exception as start_err:
                        if runtime.stream.credentials_refused:
                            _report_connection_conflict(hass, runtime, entry, notification_id)
                            stream_reconnect.restart_refused_stream(runtime.stream)
                            return
                        _LOGGER.warning("MQTT reconnect after credential refresh failed: %s", start_err)
                        stream_reconnect.recover_failed_start(runtime.stream)
                    return

                except (TimeoutError, aiohttp.ClientError) as err:
                    # BMW's token endpoint could not be reached, which says
                    # nothing about the credentials: no reauth, and no attempt
                    # counted against them. The stream is stopped, so hand it to
                    # the reconnect chain, and let the next refusal refresh again
                    # rather than count as a refresh tried moments ago.
                    _LOGGER.warning(
                        "Token refresh after unauthorized could not reach BMW for entry %s: %s",
                        entry.entry_id,
                        err,
                    )
                    runtime.last_refresh_attempt = 0.0
                    stream_reconnect.restart_refused_stream(runtime.stream)
                    return

                except CardataAuthError as err:
                    # Check if this is just a concurrent refresh attempt (not a real failure)
                    if ERR_TOKEN_REFRESH_IN_PROGRESS in str(err):
                        _LOGGER.debug(
                            "Token refresh skipped for entry %s: another refresh already in progress",
                            entry.entry_id,
                        )
                        # Not an unauthorized attempt. The stream is stopped
                        # though, and the other refresh only restarts it when
                        # it is the refresh loop with a new token, so hand it to
                        # the reconnect chain, which picks up the new token.
                        stream_reconnect.restart_refused_stream(runtime.stream)
                        return
                    if err.status not in (400, 401, 403):
                        # A rate limit or a reply that is not JSON says nothing
                        # about the credentials, and a reauth would pause the
                        # polling until a reconnect: try again like a refresh
                        # that could not reach BMW. Setup no longer fails on a
                        # stream refusal, so this is also where one at startup,
                        # on an expired token, ends up.
                        _LOGGER.warning(
                            "Token refresh after unauthorized failed for entry %s: %s; trying again later",
                            entry.entry_id,
                            err,
                        )
                        runtime.last_refresh_attempt = 0.0
                        stream_reconnect.restart_refused_stream(runtime.stream)
                        return
                    _LOGGER.warning(
                        "Token refresh after unauthorized failed for entry %s: %s",
                        entry.entry_id,
                        err,
                    )
                    if runtime and runtime.unauthorized_protection:
                        runtime.unauthorized_protection.record_attempt()
                        _LOGGER.debug("Token refresh failed, attempt recorded")
            elif now - runtime.last_refresh_success < 30:
                # Refused again with tokens BMW issued moments ago, after a
                # restart that failed short of BMW's answer: the credentials
                # are not the problem, so a reauth would not help. The API
                # says nothing about the stream, and reports again after its
                # own backoff, when the refresh path is open again.
                if from_api:
                    return
                _report_connection_conflict(hass, runtime, entry, notification_id)
                stream_reconnect.restart_refused_stream(runtime.stream)
                return
            else:
                runtime.reauth_pending = True
                _LOGGER.debug(
                    "Token refresh attempted recently for entry %s; will trigger reauth",
                    entry.entry_id,
                )

            if now - runtime.last_reauth_attempt < 30:
                _LOGGER.debug(
                    "Recent reauth already attempted for entry %s; skipping new flow",
                    entry.entry_id,
                )
                return

            # Abort the old flow before taking the hold for the new one: its
            # removal releases the hold it had.
            if runtime.reauth_flow_id:
                with suppress(Exception):
                    hass.config_entries.flow.async_abort(runtime.reauth_flow_id)
                runtime.reauth_flow_id = None

            runtime.reauth_in_progress = True
            runtime.last_reauth_attempt = now
            runtime.reauth_pending = False
            _LOGGER.warning("BMW stream unauthorized; starting reauth flow")

            persistent_notification.async_create(
                hass,
                "Authorization failed for BMW CarData. Please reauthorize the integration.",
                title="Bmw Cardata",
                notification_id=notification_id,
            )

            flow_result = await hass.config_entries.flow.async_init(
                DOMAIN,
                context={"source": SOURCE_REAUTH, "entry_id": entry.entry_id},
                data={**entry.data, "entry_id": entry.entry_id},
            )
            if isinstance(flow_result, dict):
                runtime.reauth_flow_id = flow_result.get("flow_id")
        finally:
            runtime._handling_unauthorized = False

    elif reason == "recovered":
        if runtime.reauth_in_progress or runtime.connection_conflict:
            runtime.reauth_in_progress = False
            runtime.connection_conflict = False
            _LOGGER.debug("BMW stream connection restored; dismissing notification")
            persistent_notification.async_dismiss(hass, notification_id)
            if runtime.reauth_flow_id:
                with suppress(Exception):
                    hass.config_entries.flow.async_abort(runtime.reauth_flow_id)
                runtime.reauth_flow_id = None
        runtime.reauth_pending = False
        runtime.last_reauth_attempt = 0.0


async def async_manual_refresh_tokens(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Manually refresh tokens (called by config_flow options)."""
    runtime: CardataRuntimeData | None = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime is None:
        raise CardataAuthError("Integration runtime not ready")

    # The user asked for new tokens, so give them new tokens instead of
    # silently keeping the ones that are already in trouble.
    await refresh_tokens_for_entry(
        entry,
        runtime.session,
        runtime.stream,
        runtime.container_manager,
        force=True,
    )


def container_signature_outdated(data: Mapping[str, Any]) -> bool:
    """Return True when the stored container predates the current descriptor list.

    The container is only rebuilt at bootstrap, so an install that has already
    bootstrapped would otherwise keep polling its original descriptor set and
    never receive descriptors added by an update.
    """
    if not data.get("hv_container_id"):
        return False
    return data.get("hv_descriptor_signature") != CardataContainerManager.compute_signature(HV_BATTERY_DESCRIPTORS)


async def async_ensure_container_for_entry(
    entry: ConfigEntry,
    hass: HomeAssistant,
    container_manager: CardataContainerManager | None,
) -> bool:
    """Ensure HV container exists for entry.

    If a container with matching descriptors is already stored, reuses it.
    Otherwise, creates a fresh one and then deletes the stale ones.

    This function should ONLY be called during bootstrap, or by the poll when
    no container is stored at all. NOT during token refresh, MQTT reconnects,
    or unauthorized errors!

    Returns True if container is ready, False otherwise.
    """
    from .const import DOMAIN
    from .container import CardataContainerError

    if container_manager is None:
        _LOGGER.warning("Cannot ensure container - no container manager available")
        return False

    data = dict(entry.data)
    hv_container_id = data.get("hv_container_id")
    stored_signature = data.get("hv_descriptor_signature")
    access_token = data.get("access_token")

    if not access_token:
        _LOGGER.warning("Cannot ensure container - no access token available")
        return False

    # Calculate desired signature
    desired_signature = CardataContainerManager.compute_signature(HV_BATTERY_DESCRIPTORS)

    # If container exists and signature matches, we're done!
    if hv_container_id and stored_signature == desired_signature:
        container_manager.sync_from_entry(hv_container_id)
        _LOGGER.debug("Using existing container %s (signature matches)", hv_container_id)
        return True

    # The in-memory rate limiter starts over with every setup, and setup runs
    # this before there is one at all. Without a note of the last failure, a
    # create BMW keeps refusing would be tried again on every restart, reload
    # and setup retry, two calls each time.
    failed_at = data.get(HV_CONTAINER_CREATE_FAILED_KEY)
    if isinstance(failed_at, (int, float)) and 0 <= time.time() - failed_at < HV_CONTAINER_CREATE_RETRY_SECONDS:
        _LOGGER.debug(
            "Not creating the HV container for entry %s: the last attempt failed %.0f seconds ago",
            entry.entry_id,
            time.time() - failed_at,
        )
        return False

    # Log reason for recreation
    if hv_container_id and stored_signature != desired_signature:
        _LOGGER.info(
            "Container signature mismatch (stored: %s, expected: %s). Recreating container with updated descriptors.",
            stored_signature,
            desired_signature,
        )
    else:
        _LOGGER.info("Creating HV container for entry %s (exists=%s)", entry.entry_id, hv_container_id is not None)

    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    rate_limiter = runtime.container_rate_limiter if runtime else None

    try:
        # Reset creates a fresh container and then deletes the old matching
        # ones, so updated descriptors are used (not loose-match reuse).
        container_id = await container_manager.async_reset_hv_container(access_token, rate_limiter)
    except CardataContainerError as err:
        _LOGGER.error(
            "Failed to create HV container for entry %s: %s",
            entry.entry_id,
            err,
        )
        # Only a create BMW turned down is held back. A timeout, a network
        # error or the local limiter carry no status, a stale token (401) is
        # refreshed, a rate limit (429) has its own backoff and a server error
        # passes, and the next attempt may well succeed after any of them.
        if err.status is not None and 400 <= err.status < 500 and err.status not in (401, 429):
            await async_update_entry_data(hass, entry, {HV_CONTAINER_CREATE_FAILED_KEY: time.time()})
        return False

    if not container_id:
        _LOGGER.error("Container creation returned no ID")
        await async_update_entry_data(hass, entry, {HV_CONTAINER_CREATE_FAILED_KEY: time.time()})
        return False

    actual_signature = container_manager.container_signature or desired_signature

    # Success! Update entry
    container_manager.sync_from_entry(container_id)

    # Sync to runtime if available
    runtime = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if runtime and runtime.container_manager:
        runtime.container_manager.sync_from_entry(container_id)

    update_data: dict[str, Any] = {
        "hv_container_id": container_id,
        "hv_descriptor_signature": actual_signature,
        "container_ids": [container_id],
        HV_CONTAINER_CREATE_FAILED_KEY: None,
    }
    await async_update_entry_data(hass, entry, update_data)
    _LOGGER.info("Ensured HV container %s for entry %s", container_id, entry.entry_id)

    return True


async def async_token_refresh_loop(hass: HomeAssistant, entry_id: str) -> None:
    """Periodically refresh tokens with exponential backoff on failure.

    This runs as a long-lived background task for the lifetime of a config entry.
    It reads runtime data from hass.data each iteration so it respects session
    recreation and credential updates.
    """
    consecutive_auth_failures = 0
    max_auth_failures = 3  # Trigger reauth after 3 consecutive auth failures
    base_backoff = DEFAULT_REFRESH_INTERVAL
    max_backoff = 4 * 60 * 60  # Cap at 4 hours

    try:
        while True:
            # Calculate backoff: normal interval, or exponential if failing
            if consecutive_auth_failures > 0:
                # Exponential backoff: 45min -> 90min -> 180min (capped at 4h)
                backoff = min(base_backoff * (2**consecutive_auth_failures), max_backoff)
                _LOGGER.debug(
                    "Token refresh backoff: %d seconds (failure %d/%d)",
                    backoff,
                    consecutive_auth_failures,
                    max_auth_failures,
                )
            else:
                backoff = base_backoff

            await asyncio.sleep(backoff)

            # Verify entry still exists after sleep
            current_entry = hass.config_entries.async_get_entry(entry_id)
            if current_entry is None:
                _LOGGER.debug("Entry %s removed, stopping token refresh loop", entry_id)
                return

            # Verify runtime still valid
            runtime: CardataRuntimeData | None = hass.data.get(DOMAIN, {}).get(entry_id)
            if runtime is None:
                _LOGGER.debug(
                    "Runtime removed for entry %s, stopping token refresh loop",
                    entry_id,
                )
                return

            try:
                # Use runtime.session (not a stale reference) so that
                # session recreation via async_recreate_session is respected
                current_session = runtime.session
                # Snapshot old token to detect actual refresh
                old_id_token = current_entry.data.get("id_token")
                # Timeout prevents hanging indefinitely on network issues
                await asyncio.wait_for(
                    refresh_tokens_for_entry(
                        current_entry,
                        current_session,
                        runtime.stream,
                        runtime.container_manager,
                        buffer_seconds=DEFAULT_REFRESH_INTERVAL,
                    ),
                    timeout=LOCK_ACQUIRE_TIMEOUT,
                )
                # Success - reset failure counters
                if consecutive_auth_failures > 0:
                    _LOGGER.info(
                        "Token refresh succeeded after %d consecutive failures",
                        consecutive_auth_failures,
                    )
                consecutive_auth_failures = 0
                # Record session success for health tracking
                runtime.record_session_success()

                # Check if token was actually refreshed
                refreshed_entry = hass.config_entries.async_get_entry(entry_id)
                if refreshed_entry and refreshed_entry.data.get("id_token") != old_id_token:
                    # Proactively reconnect MQTT with fresh credentials.
                    # This prevents BMW from disconnecting us when the old
                    # token expires (~1h), eliminating the hourly disconnect
                    # /reconnect cycle.
                    try:
                        _LOGGER.debug("Reconnecting MQTT with refreshed credentials")
                        await runtime.stream.async_stop()
                        await runtime.stream.async_start()
                    except Exception as err:
                        _LOGGER.warning("Proactive MQTT reconnect after token refresh failed: %s", err)
                        # async_stop succeeded but async_start failed, so the
                        # stream is down. Leave the retries to the reconnect
                        # chain rather than until the next token refresh.
                        stream_reconnect.recover_failed_start(runtime.stream)

            except CardataAuthError as err:
                # Check if this is just a concurrent refresh attempt (not a real failure)
                if ERR_TOKEN_REFRESH_IN_PROGRESS in str(err):
                    _LOGGER.debug("Token refresh skipped: another refresh already in progress")
                    # Don't count as a failure - another refresh is handling it
                    continue

                consecutive_auth_failures += 1
                _LOGGER.error(
                    "Token refresh failed (%d/%d): %s",
                    consecutive_auth_failures,
                    max_auth_failures,
                    err,
                )

                # After max failures, trigger reauth flow and stop retrying
                if consecutive_auth_failures >= max_auth_failures:
                    _LOGGER.error(
                        "Token refresh failed %d consecutive times; triggering reauth flow",
                        consecutive_auth_failures,
                    )
                    # Re-fetch entry in case it changed during token refresh
                    reauth_entry = hass.config_entries.async_get_entry(entry_id)
                    if reauth_entry:
                        # BMW has stopped issuing tokens, so whatever we concluded
                        # from it still accepting them no longer holds.
                        runtime.connection_conflict = False
                        await handle_stream_error(hass, reauth_entry, "unauthorized")
                    # Continue loop but with max backoff until reauth succeeds
                    # The reauth flow will update credentials and reset state

            except TimeoutError:
                _LOGGER.warning("Token refresh timed out after 60 seconds")
                # Timeout is transient - don't count as auth failure
                # But track for session health
                runtime = hass.data.get(DOMAIN, {}).get(entry_id)
                if runtime and runtime.record_session_failure():
                    await runtime.async_recreate_session(entry_id)

            except aiohttp.ClientError as err:
                _LOGGER.warning("Token refresh network error: %s", err)
                # Network errors may indicate unhealthy session
                runtime = hass.data.get(DOMAIN, {}).get(entry_id)
                if runtime and runtime.record_session_failure():
                    await runtime.async_recreate_session(entry_id)

            except Exception as err:
                _LOGGER.exception("Token refresh crashed with unexpected error: %s", err)
                # Unknown errors - don't count as auth failure but log

    except asyncio.CancelledError:
        return

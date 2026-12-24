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


"""Tests for a token refresh whose caller goes away before BMW answers."""

import asyncio
import time
from contextlib import ExitStack
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_CLOSE, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CoreState
from pytest_homeassistant.common import MockConfigEntry

from custom_components.cardata import auth, runtime
from custom_components.cardata.auth import CardataContainerManager, async_manual_refresh_tokens
from custom_components.cardata.const import BOOTSTRAP_COMPLETE, DOMAIN, HV_BATTERY_DESCRIPTORS
from custom_components.cardata.device_flow import CardataAuthError
from custom_components.cardata.stream import CardataStreamManager

CLIENT_ID = "31C3B263-A9B7-4C8E-B123-456789ABCDEF"


class _Bmw:
    """A token endpoint that takes each refresh token once."""

    def __init__(self) -> None:
        self.live = "refresh-0"
        self.calls = 0
        self.delay = 0.0
        self.asked = asyncio.Event()

    async def refresh(self, session, *, refresh_token, **_kwargs):
        self.calls += 1
        if refresh_token != self.live:
            raise CardataAuthError("Token refresh failed (400): {}", status=400)
        self.live = f"refresh-{self.calls}"
        answer = {
            "access_token": f"access-{self.calls}",
            "refresh_token": self.live,
            "id_token": f"id-{self.calls}",
            "expires_in": 0,
        }
        self.asked.set()
        if self.delay:
            await asyncio.sleep(self.delay)
        if session.closed:
            raise aiohttp.ClientConnectionError("Connection closed")
        return answer


@pytest.fixture
def bmw():
    cloud = _Bmw()
    with ExitStack() as stack:
        for each in (
            patch.object(auth, "refresh_tokens", cloud.refresh),
            patch.object(CardataStreamManager, "async_start", AsyncMock()),
            patch("custom_components.cardata.lifecycle.async_telematic_poll_loop", AsyncMock()),
        ):
            stack.enter_context(each)
        yield cloud


def _entry(hass, **data) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        unique_id=CLIENT_ID,
        data={
            "client_id": CLIENT_ID,
            "gcid": "gcid-1",
            "id_token": "id-0",
            "access_token": "access-0",
            "refresh_token": "refresh-0",
            "expires_in": 3600,
            "received_at": time.time() - 7200,
            BOOTSTRAP_COMPLETE: True,
            "allowed_vins": [],
            "hv_container_id": "c1",
            "hv_descriptor_signature": CardataContainerManager.compute_signature(HV_BATTERY_DESCRIPTORS),
            **data,
        },
    )
    entry.add_to_hass(hass)
    return entry


async def _loop_refreshing(hass, bmw, delay: float = 0.1) -> MockConfigEntry:
    """Return a loaded entry whose refresh loop is waiting for BMW's answer."""
    entry = _entry(hass)
    with patch.object(auth, "DEFAULT_REFRESH_INTERVAL", 0.01):
        assert await hass.config_entries.async_setup(entry.entry_id)
        bmw.asked.clear()
        bmw.delay = delay
        await asyncio.wait_for(bmw.asked.wait(), 5)
    return entry


async def test_a_reload_keeps_the_token(hass, bmw):
    entry = await _loop_refreshing(hass, bmw)

    assert await hass.config_entries.async_reload(entry.entry_id)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.data["refresh_token"] == bmw.live
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(("age", "refreshes"), [(5 * 60, 0), (15 * 60, 1)])
async def test_a_setup_keeps_a_token_that_is_new(hass, bmw, age, refreshes):
    """The refresh loop only looks at it after 45 minutes, so it has to last that long."""
    entry = _entry(hass, received_at=time.time() - age)

    assert await hass.config_entries.async_setup(entry.entry_id)

    assert bmw.calls == refreshes
    assert entry.data["refresh_token"] == bmw.live
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_stop_keeps_the_token(hass, bmw):
    entry = await _loop_refreshing(hass, bmw)

    await hass.async_stop(force=True)

    assert entry.data["refresh_token"] == bmw.live


async def test_a_stop_during_setup_keeps_the_token(hass, bmw):
    """A setup being tried again is a background task, which a stop cancels."""
    entry = _entry(hass)
    bmw.delay = 0.1
    hass.async_create_background_task(entry.async_setup_locked(hass), "retry")
    await asyncio.wait_for(bmw.asked.wait(), 5)

    await hass.async_stop(force=True)

    assert bmw.live == "refresh-1"
    assert entry.data["refresh_token"] == bmw.live


async def test_a_setup_that_is_cancelled_keeps_the_token(hass, bmw):
    """The failed setup closes the session the refresh is using."""
    entry = _entry(hass)
    bmw.delay = 0.1
    setup = hass.async_create_background_task(entry.async_setup_locked(hass), "retry")
    await asyncio.wait_for(bmw.asked.wait(), 5)

    setup.cancel()
    await asyncio.wait([setup])

    assert entry.data["refresh_token"] == bmw.live == "refresh-1"


async def test_an_unload_does_not_wait_for_ever(hass, bmw):
    entry = await _loop_refreshing(hass, bmw, delay=3600)

    with patch.object(runtime, "HTTP_TIMEOUT", 0.05):
        assert await asyncio.wait_for(hass.config_entries.async_unload(entry.entry_id), 5)
    await asyncio.sleep(0)

    assert entry.state is ConfigEntryState.NOT_LOADED
    assert not runtime._token_refreshes


async def test_a_caller_joins_the_refresh_left_running(hass, bmw):
    """The refresh loop stops waiting after a minute; the next caller must not offer the same token."""
    entry = _entry(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    bmw.delay = 0.1
    bmw.calls = 1

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(async_manual_refresh_tokens(hass, entry), 0.01)
    await async_manual_refresh_tokens(hass, entry)

    assert bmw.calls == 2
    assert entry.data["refresh_token"] == bmw.live
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_refresh_given_up_is_a_timeout_for_its_caller(hass, bmw):
    """A cancellation would end the caller, which nobody cancelled."""
    entry = _entry(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    bmw.delay = 3600
    caller = asyncio.ensure_future(async_manual_refresh_tokens(hass, entry))
    await asyncio.sleep(0.01)

    with patch.object(runtime, "HTTP_TIMEOUT", 0.01):
        await runtime.async_settle_token_refresh(entry.entry_id)
        with pytest.raises(TimeoutError):
            await caller

    bmw.delay = 0
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_new_session_waits_for_a_refresh_on_the_old_one(hass, bmw):
    entry = await _loop_refreshing(hass, bmw)
    data = hass.data[DOMAIN][entry.entry_id]
    data._consecutive_session_failures = data._SESSION_FAILURE_THRESHOLD
    old_session = data.session

    assert await data.async_recreate_session(entry.entry_id)

    assert old_session.closed
    assert entry.data["refresh_token"] == bmw.live
    bmw.delay = 0
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_new_authorization_is_not_overwritten(hass, bmw):
    """The refresh under way belongs to the authorization the user just replaced."""
    entry = await _loop_refreshing(hass, bmw)
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "refresh_token": "authorized", "id_token": "authorized-id"}
    )

    await runtime.async_settle_token_refresh(entry.entry_id)

    assert entry.data["refresh_token"] == "authorized"
    assert entry.data["id_token"] == "authorized-id"
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_refresh_waiting_its_turn_does_not_start_during_an_unload(hass, bmw):
    """The unload waits for the first refresh only, then closes the session."""
    entry = await _loop_refreshing(hass, bmw, delay=0)
    bmw.delay = 0.1
    callers = [asyncio.ensure_future(async_manual_refresh_tokens(hass, entry)) for _ in range(2)]
    await asyncio.sleep(0.01)
    calls = bmw.calls

    await hass.config_entries.async_unload(entry.entry_id)
    first, second = await asyncio.gather(*callers, return_exceptions=True)

    assert first is None
    assert isinstance(second, TimeoutError)
    assert bmw.calls == calls
    assert entry.data["refresh_token"] == bmw.live


async def test_a_refresh_asked_for_during_a_stop_does_not_hold_it_up(hass, bmw):
    """Home Assistant waits for every task started after the stop event, retries included."""
    entry = _entry(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    bmw.delay = 3600
    calls = bmw.calls
    results = []

    async def refresh(_event):
        results.extend(await asyncio.gather(async_manual_refresh_tokens(hass, entry), return_exceptions=True))

    hass.bus.async_listen(EVENT_HOMEASSISTANT_STOP, refresh)
    await asyncio.wait_for(hass.async_stop(force=True), 5)

    assert isinstance(results[0], TimeoutError)
    assert bmw.calls == calls


async def test_no_refresh_starts_after_the_last_write_to_disk(hass, bmw):
    """The new refresh token would be gone with Home Assistant."""
    entry = _entry(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    calls = bmw.calls
    results = []

    async def refresh(_event):
        results.extend(await asyncio.gather(async_manual_refresh_tokens(hass, entry), return_exceptions=True))

    hass.bus.async_listen(EVENT_HOMEASSISTANT_CLOSE, refresh)
    await hass.async_stop(force=True)

    assert isinstance(results[0], TimeoutError)
    assert bmw.calls == calls


async def test_a_first_setup_during_a_stop_knows_about_it(hass):
    """The stop event has come and gone by then."""
    hass.set_state(CoreState.stopping)
    runtime.async_watch_for_stop(hass)

    hass.set_state(CoreState.not_running)

    assert runtime.is_stopping(hass)


async def test_an_unload_while_the_session_is_replaced_leaves_none_open(hass, bmw):
    entry = await _loop_refreshing(hass, bmw)
    data = hass.data[DOMAIN][entry.entry_id]
    data._consecutive_session_failures = data._SESSION_FAILURE_THRESHOLD
    old_session = data.session
    replacing = asyncio.ensure_future(data.async_recreate_session(entry.entry_id))
    await asyncio.sleep(0.01)

    replacing.cancel()
    await hass.config_entries.async_unload(entry.entry_id)

    assert old_session.closed
    assert data.session.closed
    assert entry.data["refresh_token"] == bmw.live


async def test_a_refresh_that_waited_uses_the_new_session(hass, bmw):
    entry = _entry(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    data = hass.data[DOMAIN][entry.entry_id]
    await data.token_refresh_lock.acquire()
    caller = asyncio.ensure_future(async_manual_refresh_tokens(hass, entry))
    await asyncio.sleep(0)

    data._consecutive_session_failures = data._SESSION_FAILURE_THRESHOLD
    assert await data.async_recreate_session(entry.entry_id)
    data.token_refresh_lock.release()
    await caller

    assert entry.data["refresh_token"] == bmw.live
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_slow_refresh_does_not_hold_up_home_assistant(hass, bmw):
    """The start of Home Assistant waits for the tasks it tracks, and BMW can take two minutes."""
    entry = await _loop_refreshing(hass, bmw, delay=3600)

    await asyncio.wait_for(hass.async_block_till_done(), 1)

    with patch.object(runtime, "HTTP_TIMEOUT", 0.01):
        await hass.config_entries.async_unload(entry.entry_id)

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

"""SOC prediction during charging for BMW CarData."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from . import soc_learning
from .const import (
    DEFAULT_DC_EFFICIENCY,
    LOCAL_POWER_TTL_SECONDS,
    MAX_ENERGY_GAP_SECONDS,
)
from .soc_types import (
    PHASES_ASSUMED,
    PHASES_CARRIED,
    PHASES_DERIVED,
    PHASES_REPORTED,
    ChargingSession,
    LearnedEfficiency,
    PendingSession,
)
from .utils import redact_vin

if TYPE_CHECKING:
    from collections.abc import Callable

_LOGGER = logging.getLogger(__name__)

# Re-export types for backward compatibility
__all__ = ["ChargingSession", "LearnedEfficiency", "PendingSession", "SOCPredictor"]


# At or above this the vehicle is quoting a line-to-line voltage, which already
# carries the sqrt(3) between two phases of the same supply.
LINE_TO_LINE_MIN_VOLTAGE = 250.0


def _ac_phase_multiplier(session: ChargingSession) -> float:
    """Power multiplier for the phase count the session currently believes.

    A line-neutral voltage scales with the number of phases in use.  A
    line-to-line voltage already carries the sqrt(3) between two phases of the
    same supply, and is left as the three phase case: BMW does report a two phase
    count, but charging on two phases of a 400 V supply is not a combination this
    can confirm.
    """
    if not session.phases or session.phases <= 1:
        return 1.0
    if session.last_voltage and session.last_voltage >= LINE_TO_LINE_MIN_VOLTAGE:
        return 1.732
    return float(min(session.phases, 3))


def _calc_ac_power_kw(session: ChargingSession) -> float | None:
    """Calculate AC power in kW from session voltage, current, and phases.

    Returns None if voltage or current are missing or non-positive.
    """
    if not session.last_voltage or not session.last_current or session.last_voltage <= 0 or session.last_current <= 0:
        return None
    return (session.last_voltage * session.last_current) / 1000.0 * _ac_phase_multiplier(session)


class SOCPredictor:
    """Predict SOC during charging sessions with learning.

    Philosophy: During charging, predict SOC based on power and time.
    When not charging, passthrough BMW's reported SOC (unless stale).
    Never fall back to stale BMW data - maintain prediction integrity.

    Learning: Track actual vs predicted SOC at session end to learn
    per-vehicle AC and DC charging efficiency using EMA.

    Key behaviors:
    - Charging: Calculate prediction from accumulated net energy, never decrease
    - Not charging + fresh BMW data: Use BMW SOC
    - Not charging + stale BMW data: Use last predicted value
    - Charging + no energy accumulated: Hold at last predicted value
    """

    # Default charging efficiency by method (used before learning)
    AC_EFFICIENCY: ClassVar[float] = 0.90  # 90% for AC charging
    DC_EFFICIENCY: ClassVar[float] = DEFAULT_DC_EFFICIENCY  # 93% for DC fast charging

    # Staleness thresholds
    BMW_SOC_STALE_MINUTES: ClassVar[float] = 30.0  # BMW SOC considered stale

    # Phase count inference (see update_phase_inference).  The estimator returns
    # the number of phases the energy actually stored would need, so the
    # thresholds sit either side of the 1 and 3 it chooses between, far enough out
    # to absorb the whole-percent SOC steps BMW reports and an uncertain
    # efficiency.  Two phases estimate close to 2 and so fall between the two
    # thresholds, leaving that charge understated rather than overstated as three.
    PHASE_DERIVE_MIN: ClassVar[float] = 2.5
    # Beyond this the arithmetic itself is suspect, most likely a battery capacity
    # that is wrong rather than a supply with more than three phases.
    PHASE_DERIVE_MAX: ClassVar[float] = 4.5
    PHASE_REVERT_MAX: ClassVar[float] = 1.5
    # Whole percentage points mean a short window is mostly rounding error.  At
    # 8 points the two endpoints can be out by at most a quarter of the gain,
    # which is why one window is not enough to act on.
    PHASE_MIN_SOC_GAIN: ClassVar[float] = 8.0
    # Rounding, a stalled integration or a swap between SOC sources can each push
    # a single window over the line.  None of them repeat reliably, so two
    # windows in a row have to agree before the count is raised.
    PHASE_REQUIRED_VOTES: ClassVar[int] = 2
    # Approaching the target the current tapers and the SOC stops tracking the
    # energy going in, so the last stretch of a charge proves nothing.
    PHASE_TAPER_MARGIN: ClassVar[float] = 5.0

    # Cap predicted SOC
    MAX_SOC: ClassVar[float] = 100.0
    # The last percent is where the current tapers and the cells balance, so
    # the energy going in says little about when the battery is full. Only a
    # BMW reading may report 100%; anything that acts on a full battery would
    # otherwise stop the charge early.
    MODEL_MAX_SOC: ClassVar[float] = 99.0

    # Charging status values that indicate active charging
    CHARGING_ACTIVE_STATES: ClassVar[frozenset[str]] = frozenset(
        {
            "CHARGINGACTIVE",
            "CHARGING_ACTIVE",
            "CHARGING",
            "CHARGING_IN_PROGRESS",
        }
    )

    def __init__(self) -> None:
        """Initialize SOC predictor."""
        # VIN -> ChargingSession for active sessions
        self._sessions: dict[str, ChargingSession] = {}

        # VIN -> bool for current charging state
        self._is_charging: dict[str, bool] = {}

        # VIN -> last known good predicted SOC (for stale fallback)
        self._last_predicted_soc: dict[str, float] = {}

        # VIN -> timestamp of last BMW SOC update
        self._last_bmw_soc_update: dict[str, datetime] = {}

        # VINs that have had predicted_soc entity signaled for creation
        self._entity_signaled: set[str] = set()

        # Learning: VIN -> LearnedEfficiency
        self._learned_efficiency: dict[str, LearnedEfficiency] = {}

        # Pending sessions awaiting BMW SOC for finalization
        self._pending_sessions: dict[str, PendingSession] = {}

        # Callback for when learning data is updated (for persistence)
        self._on_learning_updated: Callable[..., None] | None = None
        self._on_save: Callable[[], None] | None = None

        # VIN -> bool for PHEV detection (has both HV battery and fuel system)
        # PHEVs need special handling: sync predicted SOC down when actual is lower
        self._is_phev: dict[str, bool] = {}

        # VIN -> charging method ("AC" or "DC"), set when method descriptor arrives
        # or session is anchored. Cleared when charging ends.
        self._charging_method: dict[str, str] = {}

        # Counter for periodic save during charging (every 10 heartbeats)
        self._periodic_save_counter: int = 0

        # VIN -> monotonic timestamp of last externally-injected (local meter)
        # power reading. While this is fresh, BMW-sourced V×A / charging.power
        # updates are suppressed. See LOCAL_POWER_TTL_SECONDS.
        self._last_local_power_update: dict[str, float] = {}

    def set_learning_callback(self, callback: Callable[[], None]) -> None:
        """Set callback to be called when learning data is updated.

        Called when efficiency actually changes (dispatches signal + saves).

        Args:
            callback: Function to call after learning updates (e.g., for persistence + sensor dispatch)
        """
        self._on_learning_updated = callback

    def set_save_callback(self, callback: Callable[[], None]) -> None:
        """Set callback for periodic data persistence (save only, no sensor dispatch).

        Args:
            callback: Function to call for periodic saves during charging sessions
        """
        self._on_save = callback

    def load_learned_efficiency(self, data: dict[str, dict[str, Any]]) -> None:
        """Load learned efficiency data from storage."""
        soc_learning.load_learned_efficiency(self, data)

    def get_session_data(self) -> dict[str, Any]:
        """Get charging session data for persistence."""
        return soc_learning.get_session_data(self)

    def load_session_data(self, data: dict[str, Any]) -> None:
        """Load charging session data from storage (v1 or v2 format)."""
        soc_learning.load_session_data(self, data)

    def set_vehicle_is_phev(self, vin: str, is_phev: bool) -> None:
        """Mark a vehicle as PHEV or not.

        PHEVs have both HV battery and fuel system. They need special handling
        because the hybrid system can deplete the battery in ways that don't
        register as "not charging" (e.g., battery recovery mode).

        Args:
            vin: Vehicle identification number
            is_phev: True if vehicle is a PHEV, False for BEV
        """
        if self._is_phev.get(vin) != is_phev:
            self._is_phev[vin] = is_phev
            _LOGGER.debug(
                "SOC: Vehicle %s marked as %s",
                redact_vin(vin),
                "PHEV" if is_phev else "BEV",
            )

    def is_phev(self, vin: str) -> bool:
        """Check if vehicle is a PHEV.

        Args:
            vin: Vehicle identification number

        Returns:
            True if PHEV, False otherwise (default to BEV behavior)
        """
        return self._is_phev.get(vin, False)

    def reset_learned_efficiency(self, vin: str, charging_method: str | None = None) -> bool:
        """Reset learned efficiency for a VIN."""
        return soc_learning.reset_learned_efficiency(self, vin, charging_method)

    def get_learned_efficiency(self, vin: str) -> LearnedEfficiency | None:
        """Get learned efficiency data for a VIN.

        Returns:
            LearnedEfficiency object if exists, None otherwise
        """
        return self._learned_efficiency.get(vin)

    def update_charging_status(self, vin: str, status: str | None) -> bool:
        """Update charging status and detect session start/end.

        Args:
            vin: Vehicle identification number
            status: Charging status string from BMW

        Returns:
            True if charging state changed
        """
        was_charging = self._is_charging.get(vin, False)
        is_now_charging = status is not None and status.upper() in self.CHARGING_ACTIVE_STATES

        self._is_charging[vin] = is_now_charging

        if not was_charging and is_now_charging:
            _LOGGER.debug("SOC: Charging started for %s", redact_vin(vin))
            # Session will be anchored when we get SOC/capacity data
        elif was_charging and not is_now_charging:
            _LOGGER.debug("SOC: Charging ended for %s", redact_vin(vin))
            # Don't end session here - wait for end_session() call with target SOC

        return was_charging != is_now_charging

    def anchor_session(
        self,
        vin: str,
        current_soc: float,
        battery_capacity_kwh: float,
        charging_method: str = "AC",
        timestamp: datetime | None = None,
        target_soc: float | None = None,
    ) -> None:
        """Anchor a new charging session or update existing anchor.

        When charging starts, establishes the baseline SOC from which
        prediction will calculate energy added.

        Args:
            vin: Vehicle identification number
            current_soc: Current BMW-reported SOC percentage
            battery_capacity_kwh: Battery capacity in kWh
            charging_method: "AC" or "DC" for efficiency selection
            timestamp: Optional timestamp (defaults to now)
            target_soc: Charge target SOC from BMW (e.g. 80%)
        """
        now = timestamp or datetime.now(UTC)

        existing = self._sessions.get(vin)
        if existing is not None:
            # Re-anchoring: maintain monotonicity (never go down)
            anchor_soc = max(current_soc, existing.last_predicted_soc)
        else:
            # Check if we have a last predicted that's higher
            last_pred = self._last_predicted_soc.get(vin, 0.0)
            anchor_soc = max(current_soc, last_pred)
            # A charge still waiting for its final SOC would otherwise be
            # finished by a reading taken during this one, counting part of
            # this charge as its gain. One lost sample is the safer outcome.
            if self._pending_sessions.pop(vin, None) is not None:
                _LOGGER.debug(
                    "SOC: Dropping the pending session for %s: a new charge started before its final SOC",
                    redact_vin(vin),
                )
                if self._on_learning_updated:
                    self._on_learning_updated(vin)

        resolved_method = self._charging_method.get(vin) or (charging_method.upper() if charging_method else "AC")
        self._charging_method[vin] = resolved_method

        self._sessions[vin] = ChargingSession(
            anchor_soc=anchor_soc,
            anchor_timestamp=now,
            battery_capacity_kwh=battery_capacity_kwh,
            last_predicted_soc=anchor_soc,
            charging_method=resolved_method,
            total_energy_kwh=0.0,
            last_power_kw=0.0,
            last_energy_update=None,
            target_soc=target_soc,
            session_start_soc=anchor_soc,
        )

        _LOGGER.debug(
            "SOC: Anchored session for %s at %.1f%% (capacity=%.1f kWh, method=%s)",
            redact_vin(vin),
            anchor_soc,
            battery_capacity_kwh,
            resolved_method,
        )

    def set_charging_method(self, vin: str, method: str) -> None:
        """Update charging method for efficiency selection.

        Normalizes the raw descriptor value to "AC" or "DC".
        If the value contains "DC" (e.g. "DC_FAST"), it's DC; otherwise AC.

        Args:
            vin: Vehicle identification number
            method: Raw charging method descriptor value
        """
        resolved = "DC" if method and "DC" in str(method).upper() else "AC"
        self._charging_method[vin] = resolved
        session = self._sessions.get(vin)
        if session:
            old_method = session.charging_method
            session.charging_method = resolved
            if old_method != session.charging_method:
                _LOGGER.debug(
                    "SOC: Charging method changed for %s: %s -> %s",
                    redact_vin(vin),
                    old_method,
                    session.charging_method,
                )

    def set_target_soc(self, vin: str, target_soc: float) -> bool:
        """Follow a charge target changed while the session runs.

        The target is captured when the session is anchored, and a raised one
        would otherwise keep the prediction pinned at the old ceiling.

        Returns:
            True if the active session's target changed
        """
        session = self._sessions.get(vin)
        if session is None or session.target_soc == target_soc:
            return False
        _LOGGER.debug(
            "SOC: Charge target changed for %s: %s -> %.0f%%",
            redact_vin(vin),
            session.target_soc,
            target_soc,
        )
        session.target_soc = target_soc
        return True

    def update_power_reading(
        self,
        vin: str,
        power_kw: float | None = None,
        aux_power_kw: float = 0.0,
        *,
        from_local: bool = False,
    ) -> None:
        """Record power update for energy accumulation.

        Args:
            vin: Vehicle identification number
            power_kw: Current gross charging power in kW (optional, for energy tracking)
            aux_power_kw: Auxiliary power consumption in kW (preheating, etc.)
            from_local: True when the reading was injected by the user's local
                meter via the update_charging_power service. When False (BMW or
                heartbeat origin), the call is suppressed while a local injection
                is still fresh (see LOCAL_POWER_TTL_SECONDS) so BMW's stale V×A
                cannot overwrite the meter's view.
        """
        now = time.time()
        if from_local:
            self._last_local_power_update[vin] = now
            local_session = self._sessions.get(vin)
            if local_session is not None:
                local_session.local_power_seen = True
                # The heartbeat replays this reading rather than rebuilding
                # BMW's last voltage times current once the reading is no
                # longer fresh: a meter that went to 0 W stays at 0 W until
                # BMW reports something new, however rarely the meter calls.
                local_session.power_is_reported = True
        else:
            last_local = self._last_local_power_update.get(vin)
            if last_local is not None and now - last_local <= LOCAL_POWER_TTL_SECONDS:
                _LOGGER.debug(
                    "Skipping BMW power update for %s: local injection is fresh (%.1fs ago)",
                    redact_vin(vin),
                    now - last_local,
                )
                return

        session = self._sessions.get(vin)
        if session:
            # Accumulate net energy if power provided
            if power_kw is not None and power_kw >= 0:
                session.accumulate_energy(power_kw, aux_power_kw, now)

                # Log every power update with current state
                _LOGGER.debug(
                    "Power update for %s: %.2f kW (aux: %.2f kW) - total energy: %.3f kWh, predicted SOC: %.1f%%",
                    redact_vin(vin),
                    power_kw,
                    aux_power_kw,
                    session.total_energy_kwh,
                    session.last_predicted_soc,
                )

    def update_bmw_soc(
        self, vin: str, soc: float, timestamp: datetime | None = None, *, from_charging_level: bool = False
    ) -> None:
        """Record BMW SOC update for staleness tracking.

        Also updates last_predicted_soc when not charging (passthrough mode).
        For PHEVs, also syncs down if actual SOC is lower than predicted
        (hybrid system can deplete battery in ways that don't register as "not charging").
        When not charging, a BEV keeps a sub-integer prediction that is within
        0.5 of the BMW SOC, since BMW reports whole percents; otherwise the
        prediction snaps to it. Attempts to finalize any pending session waiting for BMW SOC.

        Args:
            vin: Vehicle identification number
            soc: BMW-reported SOC percentage
            timestamp: Optional timestamp (defaults to now)
        """
        now = timestamp or datetime.now(UTC)
        self._last_bmw_soc_update[vin] = now

        is_charging = self._is_charging.get(vin, False)
        current_predicted = self._last_predicted_soc.get(vin)
        session = self._sessions.get(vin)

        # For PHEVs during AC charging: the real HV battery header is authoritative
        # and may move both up and down (battery recovery mode, hybrid management, etc).
        # charging.level is BMW's own SOC prediction — ignored in both directions for PHEVs.
        # DC charging falls through to the BEV path (up-only sync).
        if (
            self._is_phev.get(vin, False)
            and current_predicted is not None
            and self._charging_method.get(vin, "AC") != "DC"
        ):
            if soc < current_predicted:
                if is_charging and from_charging_level:
                    # charging.level is BMW's own prediction — ignore for PHEVs.
                    _LOGGER.debug(
                        "SOC: PHEV %s charging.level (%.1f%%) < predicted (%.1f%%), ignoring BMW prediction",
                        redact_vin(vin),
                        soc,
                        current_predicted,
                    )
                else:
                    _LOGGER.debug(
                        "SOC: PHEV %s actual (%.1f%%) < predicted (%.1f%%), syncing down",
                        redact_vin(vin),
                        soc,
                        current_predicted,
                    )
                    self._last_predicted_soc[vin] = soc
                    if session is not None:
                        # Update display value so monotonicity guard doesn't
                        # immediately override the sync-down on the next prediction.
                        session.last_predicted_soc = soc
                        if not is_charging:
                            # Not charging: full reset — anchor + energy
                            session.anchor_soc = soc
                            session.total_energy_kwh = 0.0
                            session.last_energy_update = time.time()
                        else:
                            # Charging, from real battery (header): full re-anchor downward
                            session.flush_pending_energy()
                            old_anchor = session.anchor_soc
                            ref_time = session.last_energy_update or session.anchor_timestamp.timestamp()
                            session.anchor_soc = soc
                            session.total_energy_kwh = 0.0
                            session.last_energy_update = time.time()
                            self._derive_power_from_soc_change(vin, session, old_anchor, soc, ref_time)
            elif not is_charging:
                # Not charging: snap to actual BMW SOC
                self._last_predicted_soc[vin] = soc
            else:
                # AC charging: sync up from real header only — charging.level ignored.
                if soc > current_predicted and not from_charging_level:
                    _LOGGER.debug(
                        "SOC: PHEV %s AC charging, real SOC %.1f%% > predicted %.1f%%, syncing up",
                        redact_vin(vin),
                        soc,
                        current_predicted,
                    )
                    self._last_predicted_soc[vin] = soc
                    if session is not None:
                        session.flush_pending_energy()
                        old_anchor = session.anchor_soc
                        ref_time = session.last_energy_update or session.anchor_timestamp.timestamp()
                        session.anchor_soc = soc
                        session.last_predicted_soc = soc
                        session.total_energy_kwh = 0.0
                        session.last_energy_update = time.time()
                        self._derive_power_from_soc_change(vin, session, old_anchor, soc, ref_time)
        elif is_charging:
            # BEV charging: only sync up (never down during charge)
            if current_predicted is None or soc > current_predicted:
                _LOGGER.debug(
                    "SOC: BEV %s charging, BMW SOC %.1f%% > predicted %s, syncing up",
                    redact_vin(vin),
                    soc,
                    f"{current_predicted:.1f}%" if current_predicted else "none",
                )
                self._last_predicted_soc[vin] = soc
                # Also re-anchor the session so get_predicted_soc() sees
                # consistent state (prevents race with SyncWorker reads)
                if session is not None:
                    session.flush_pending_energy()
                    old_anchor = session.anchor_soc
                    ref_time = session.last_energy_update or session.anchor_timestamp.timestamp()
                    session.anchor_soc = soc
                    session.last_predicted_soc = soc
                    session.total_energy_kwh = 0.0
                    session.last_energy_update = time.time()
                    # Keep last_power_kw + reset gap to now for extrapolation continuity
                    self._derive_power_from_soc_change(vin, session, old_anchor, soc, ref_time)
        else:
            # BEV not charging: BMW header reports integer SOC, so a sub-integer
            # prediction within 0.5pp is still consistent with the same rounded
            # value. Snapping would discard accuracy across short charging pauses.
            if current_predicted is None or abs(current_predicted - soc) >= 0.5:
                self._last_predicted_soc[vin] = soc

        # Try to finalize pending session if one exists
        self.try_finalize_pending_session(vin, soc, time.time())

    def use_reported_power(
        self,
        vin: str,
        power_kw: float,
        voltage: float | None,
        current: float | None,
        aux_power_kw: float,
    ) -> None:
        """Apply BMW's own charging power, noting the conditions behind it.

        The voltage and current still have to be recorded, because they key the
        efficiency matrix and pick the efficiency the prediction uses, or a 32 A
        charge ends up filed under whatever the last one drew.  They must not be
        turned back into a power figure though: the heartbeat recomputes the
        product every 30 seconds and would undo this choice almost at once.
        """
        session = self._sessions.get(vin)
        if session is not None:
            if voltage:
                session.last_voltage = voltage
            if current:
                session.last_current = current
            session.power_is_reported = True
        self.update_power_reading(vin, power_kw, aux_power_kw=aux_power_kw)

    def adopt_carried_over_phases(self, vin: str, phases: int | None) -> None:
        """Take a phase count left over from an earlier charge as a starting point.

        BMW resets phaseNumber to one phase when a charge ends, so a leftover of
        one says nothing.  Anything higher was reported while a real charge was
        running, most likely at the same wallbox, and beats assuming a single
        phase.  It is held the same way an inferred count is, so the same
        measurement withdraws it if this charge turns out to be a different
        supply, which is the part BMW's own stale value cannot do.

        Only taken before any energy has been integrated, so the whole session is
        accounted for under one count.
        """
        session = self._sessions.get(vin)
        if session is None or phases is None or phases <= 1:
            return
        if session.phases_source != PHASES_ASSUMED or session.phases > 1:
            return
        if session.session_total_energy_kwh > 0:
            return
        session.phases = phases
        session.phases_source = PHASES_CARRIED
        _LOGGER.debug(
            "SOC: %s starting from the %d phases left over from an earlier charge",
            redact_vin(vin),
            phases,
        )

    def update_phase_inference(self, vin: str, bmw_soc: float) -> None:
        """Infer the AC phase count from the energy the battery actually took.

        BMW does not always send phaseNumber for a charge, and the value it left
        behind from the previous one is discarded as stale, so the session falls
        back to a single phase.  On a three phase charge that understates the
        power by a factor of three and every estimate built on it.

        The battery gives the answer away.  Inverting the model that produced the
        prediction says how many phases the energy stored would have needed:

            phases = m x (stored / efficiency + auxiliary) / gross modelled

        where m is the multiplier the model has been applying over the window.
        Comparing gross to gross matters: measuring both sides after auxiliary
        load is deducted biases the answer upward, worst at low current, which is
        the direction that would wrongly call a charge three phase.

        Auxiliary energy comes from the difference between the two accumulators
        rather than from elapsed time, so a capped gap in the integration is
        reflected on both sides instead of inventing energy that was never
        counted.  The window opens once energy tracking is running, so a late
        first power reading cannot masquerade as extra gain.  The efficiency is
        the fixed default rather than the learned figure, which is itself keyed on
        the phase count and would feed the guess back into its own input.

        Only used where the evidence is unambiguous, and it takes two windows in
        a row to act, because rounding and stalled integration can each carry a
        single window over the line but neither repeats reliably.

        Withdrawing an inferred count re-anchors the prediction to the BMW reading
        that disproved it.  Putting the phase count back would otherwise fix the
        rate while leaving the level: energy banked under the wrong multiplier
        stays in the accumulator, and during a charge the prediction never comes
        down of its own accord.

        A session reloaded from disk is judged too, unlike learning.  Each verdict
        rests on what was gathered since the window opened, which is after the
        reload, so the gaps that make a restored session unfit to learn from do
        not reach it.  Barring them would freeze an inferred count with no way
        back.
        """
        session = self._sessions.get(vin)
        if session is None or not self._is_charging.get(vin, False):
            return
        if session.charging_method == "DC":
            return
        # A plug-in hybrid is very unlikely to have a three phase charger, and its
        # header updates are filtered against the prediction this would produce.
        if self._is_phev.get(vin, False):
            return
        if session.battery_capacity_kwh <= 0 or not session.capacity_trusted:
            return
        # A line-to-line reading means a wiring convention this cannot confirm.
        if not session.last_voltage or session.last_voltage >= LINE_TO_LINE_MIN_VOLTAGE:
            return
        # Meter readings are not scaled by the phase count, so any session
        # carrying them has nothing here to correct and no usable evidence.
        if session.local_power_seen:
            return
        # Near the ceiling the SOC stops keeping up with the energy going in, which
        # would read as a charge storing far less than the model says it should.
        if bmw_soc >= self._ceiling(session) - self.PHASE_TAPER_MARGIN:
            return

        if session.phase_probe_soc is None:
            if session.session_gross_energy_kwh > 0:
                self._open_phase_probe(session, bmw_soc)
            return

        # Energy the integration could not count is missing from the modelled
        # side only, so the window would read as a charge storing more than it
        # should.  Unlike rounding this repeats for as long as the sampling stays
        # slow, so voting cannot absorb it and the window has to be abandoned.
        if session.energy_uncounted:
            session.phase_votes = 0
            self._open_phase_probe(session, bmw_soc)
            return

        soc_gain = bmw_soc - session.phase_probe_soc
        gross = session.session_gross_energy_kwh - session.phase_probe_gross
        if soc_gain < self.PHASE_MIN_SOC_GAIN or gross <= 0:
            return

        auxiliary = max(gross - (session.session_total_energy_kwh - session.phase_probe_energy), 0.0)
        stored = soc_gain / 100.0 * session.battery_capacity_kwh
        multiplier = _ac_phase_multiplier(session)
        needed = multiplier * (stored / self.AC_EFFICIENCY + auxiliary) / gross

        derivable = session.phases_source == PHASES_ASSUMED and session.phases <= 1
        too_low = self.PHASE_DERIVE_MIN <= needed <= self.PHASE_DERIVE_MAX
        # A count carried over from an earlier charge is ours to withdraw too:
        # BMW never confirmed it for this plug-in.
        ours = session.phases_source in (PHASES_DERIVED, PHASES_CARRIED)
        too_high = ours and needed <= self.PHASE_REVERT_MAX

        if not (derivable and too_low) and not too_high:
            session.phase_votes = 0
            self._open_phase_probe(session, bmw_soc)
            return

        session.phase_votes += 1
        self._open_phase_probe(session, bmw_soc)
        # Raising the count is the risky direction and has to be voted for twice.
        # Withdrawing one only returns to the conservative default, so it is acted
        # on at once rather than leaving the prediction running away meanwhile.
        if not too_high and session.phase_votes < self.PHASE_REQUIRED_VOTES:
            return

        session.phase_votes = 0
        session.phases_changed_gross_kwh = session.session_gross_energy_kwh
        if too_high:
            was = session.phases
            source = session.phases_source
            session.phases = 1
            session.phases_source = PHASES_ASSUMED
            self._unwind_derived_phases(vin, session, bmw_soc)
            _LOGGER.info(
                "SOC: %s stored only %.2f kWh, which needs %.1f phases; withdrawing the %s "
                "%d-phase charge and re-anchoring to %.1f%%",
                redact_vin(vin),
                stored,
                needed,
                source,
                was,
                bmw_soc,
            )
            return

        session.phases = 3
        session.phases_source = PHASES_DERIVED
        _LOGGER.info(
            "SOC: %s stored %.2f kWh while charging on what looked like one phase, which needs "
            "%.1f phases to explain; treating the charge as 3-phase until BMW says otherwise",
            redact_vin(vin),
            stored,
            needed,
        )

    @staticmethod
    def _open_phase_probe(session: ChargingSession, bmw_soc: float) -> None:
        """Start a fresh measuring window for the phase inference."""
        session.phase_probe_soc = bmw_soc
        session.phase_probe_energy = session.session_total_energy_kwh
        session.phase_probe_gross = session.session_gross_energy_kwh
        session.energy_uncounted = False

    def _unwind_derived_phases(self, vin: str, session: ChargingSession, bmw_soc: float) -> None:
        """Drop the prediction back to the reading that disproved the inference.

        The energy banked while the count was too high cannot be picked apart from
        the rest, and during a charge nothing brings the prediction down again, so
        the session re-anchors on BMW's own figure the same way it would if that
        figure had overtaken the prediction.
        """
        session.anchor_soc = bmw_soc
        session.last_predicted_soc = bmw_soc
        session.total_energy_kwh = 0.0
        session.last_energy_update = time.time()
        self._last_predicted_soc[vin] = bmw_soc

    def _derive_power_from_soc_change(
        self,
        vin: str,
        session: ChargingSession,
        old_anchor_soc: float,
        new_soc: float,
        ref_time: float,
    ) -> None:
        """Derive implied charging power from SOC change for vehicles without power telemetry.

        When BMW SOC re-anchors upward and no real power data exists, compute the
        average power from the SOC delta and set it as last_power_kw so the heartbeat
        can extrapolate between BMW polls. Real power data overwrites this if it
        arrives later via accumulate_energy().

        Args:
            vin: Vehicle identification number
            session: Active charging session (already re-anchored)
            old_anchor_soc: Anchor SOC before re-anchor
            new_soc: New BMW SOC that triggered re-anchor
            ref_time: Unix timestamp of the reference point (old last_energy_update or anchor)
        """
        if session.last_power_kw > 0:
            return
        # A session that had real power, from BMW or the user's meter, is not
        # one without telemetry: its zero means the charge stopped, and a
        # power worked back from a later SOC step would start it again.
        if session.power_is_reported or session.local_power_seen or session.last_voltage:
            return
        if new_soc <= old_anchor_soc:
            return
        if session.battery_capacity_kwh <= 0:
            return

        elapsed_seconds = time.time() - ref_time
        if elapsed_seconds < 300:
            return

        efficiency = self.DC_EFFICIENCY if session.charging_method == "DC" else self.AC_EFFICIENCY
        energy_in_battery = (new_soc - old_anchor_soc) / 100.0 * session.battery_capacity_kwh
        implied_power = energy_in_battery / (elapsed_seconds / 3600.0 * efficiency)

        session.last_power_kw = implied_power
        session.power_is_derived = True

        _LOGGER.debug(
            "SOC: Derived charging power for %s: %.2f kW (%.1f%% -> %.1f%% over %.0f min)",
            redact_vin(vin),
            implied_power,
            old_anchor_soc,
            new_soc,
            elapsed_seconds / 60.0,
        )

    def end_session(
        self,
        vin: str,
        current_soc: float,
        target_soc: float | None = None,
    ) -> None:
        """End a charging session and attempt to finalize learning."""
        soc_learning.end_session(self, vin, current_soc, target_soc)

    def try_finalize_pending_session(self, vin: str, bmw_soc: float, soc_timestamp: float) -> bool:
        """Attempt to finalize a pending session with fresh BMW SOC."""
        return soc_learning.try_finalize_pending_session(self, vin, bmw_soc, soc_timestamp)

    def _modelled_soc(self, vin: str, session: ChargingSession) -> tuple[float, float, float]:
        """SOC the energy since the anchor brings the battery to, uncapped.

        Returns the SOC, the energy stored and the efficiency it was worked out
        at. The battery capacity must be positive.
        """
        # Get efficiency (learned or default) with charging parameters
        phases = session.phases
        voltage = session.last_voltage if session.last_voltage else 230.0
        current = session.last_current if session.last_current else 16.0
        efficiency = soc_learning.get_efficiency(
            self._learned_efficiency,
            vin,
            session.charging_method,
            phases,
            voltage,
            current,
        )

        # Use accumulated net energy (already has aux subtracted)
        energy_added_kwh = session.total_energy_kwh * efficiency

        # Extrapolate energy since last power reading using last known power.
        # Provides smooth SOC updates between sparse API polls. Cap gap to
        # MAX_ENERGY_GAP_SECONDS to match accumulate_energy(). Without the cap,
        # long MQTT gaps inflate prediction, then "never decrease" locks in
        # the inflated value creating visible plateaus.
        if session.last_power_kw > 0 and session.last_energy_update is not None:
            now_ts = time.time()
            gap = now_ts - session.last_energy_update
            if gap > 0:
                capped_gap = min(gap, MAX_ENERGY_GAP_SECONDS)
                net_power = max(session.last_power_kw - session.last_aux_kw, 0.0)
                extra_kwh = net_power * (capped_gap / 3600.0) * efficiency
                energy_added_kwh += extra_kwh

        # Convert to SOC percentage
        soc_added = (energy_added_kwh / session.battery_capacity_kwh) * 100.0
        return session.anchor_soc + soc_added, energy_added_kwh, efficiency

    def get_predicted_soc(
        self,
        vin: str,
        bmw_soc: float | None = None,
    ) -> float | None:
        """Calculate predicted SOC based on accumulated energy.

        Uses trapezoidal-integrated net energy (accumulated in real time via
        update_power_reading) instead of instantaneous power * elapsed time.
        This handles power variations (DC taper, cold-battery ramp-up, grid
        fluctuations) naturally.

        Args:
            vin: Vehicle identification number
            bmw_soc: Current BMW-reported SOC (for passthrough when not charging)

        Returns:
            Predicted SOC percentage, or None if no data available
        """
        # Not charging? Return last known predicted value
        if not self._is_charging.get(vin, False):
            return self._get_passthrough_soc(vin, bmw_soc)

        # Charging - calculate prediction
        session = self._sessions.get(vin)
        if session is None:
            # Charging but no session anchored (no capacity data yet)
            # Follow BMW SOC directly, only going up (monotonicity during charging)
            current_pred = self._last_predicted_soc.get(vin)
            if bmw_soc is not None:
                # Take the higher of BMW SOC and current prediction
                result = max(bmw_soc, current_pred) if current_pred is not None else bmw_soc
                if current_pred is None or result > current_pred:
                    self._last_predicted_soc[vin] = result
                    _LOGGER.debug(
                        "SOC: No session for %s, following BMW SOC %.1f%%",
                        redact_vin(vin),
                        result,
                    )
                return result
            return current_pred

        # No energy accumulated and no power data to extrapolate from —
        # check if BMW SOC is higher and re-anchor to follow it.
        if session.total_energy_kwh == 0 and (session.last_power_kw <= 0 or session.last_energy_update is None):
            if bmw_soc is not None and bmw_soc > session.last_predicted_soc:
                _LOGGER.debug(
                    "SOC: Re-anchoring for %s: BMW SOC %.1f%% > predicted %.1f%% (no power data)",
                    redact_vin(vin),
                    bmw_soc,
                    session.last_predicted_soc,
                )
                session.anchor_soc = bmw_soc
                session.last_predicted_soc = bmw_soc
                self._last_predicted_soc[vin] = bmw_soc
                return bmw_soc
            return session.last_predicted_soc

        # Guard against invalid capacity (corrupted storage)
        if session.battery_capacity_kwh <= 0:
            return session.last_predicted_soc

        predicted_soc, energy_added_kwh, efficiency = self._modelled_soc(vin, session)

        # Apply constraints: cap what the model alone may claim, never decrease,
        # cap at target, then cap at 100%. The model is capped before the
        # floor so that a BMW reading of 100% stands.
        predicted_soc = min(predicted_soc, self._model_ceiling(session))
        predicted_soc = max(predicted_soc, session.last_predicted_soc)
        if session.target_soc is not None:
            predicted_soc = min(predicted_soc, session.target_soc)
        predicted_soc = min(predicted_soc, self.MAX_SOC)

        # Re-anchor upward: BMW SOC is ground truth, always sync up
        # Handles efficiency losses, missed updates, or restored sessions with stale energy
        if bmw_soc is not None and bmw_soc > predicted_soc:
            _LOGGER.debug(
                "SOC: Re-anchoring %s upward: BMW SOC %.1f%% > predicted %.1f%% (resetting energy)",
                redact_vin(vin),
                bmw_soc,
                predicted_soc,
            )
            session.anchor_soc = bmw_soc
            session.last_predicted_soc = bmw_soc
            session.total_energy_kwh = 0.0
            session.last_energy_update = time.time()
            # Keep last_power_kw + reset gap to now for extrapolation continuity
            self._last_predicted_soc[vin] = bmw_soc
            return bmw_soc

        # Update session and global tracking
        session.last_predicted_soc = predicted_soc
        self._last_predicted_soc[vin] = predicted_soc

        _LOGGER.debug(
            "SOC: Predicted %.1f%% for %s (anchor=%.1f%%, +%.2f kWh net, eff=%.0f%%)",
            predicted_soc,
            redact_vin(vin),
            session.anchor_soc,
            energy_added_kwh,
            efficiency * 100,
        )

        return predicted_soc

    def _get_passthrough_soc(self, vin: str, bmw_soc: float | None) -> float | None:
        """Get SOC when not charging (returns last known predicted value).

        Args:
            vin: Vehicle identification number
            bmw_soc: BMW-reported SOC (may be None)

        Returns:
            Last predicted SOC value, or bmw_soc as fallback
        """
        # Return the last predicted value (set by update_bmw_soc)
        last_pred = self._last_predicted_soc.get(vin)
        if last_pred is not None:
            # Check if BMW SOC data is stale (for logging only)
            last_bmw_update = self._last_bmw_soc_update.get(vin)
            if last_bmw_update is not None:
                time_since_bmw = (datetime.now(UTC) - last_bmw_update).total_seconds() / 60.0
                if time_since_bmw > self.BMW_SOC_STALE_MINUTES:
                    _LOGGER.debug(
                        "SOC: BMW data stale for %s (%.1f min), using last predicted %.1f%%",
                        redact_vin(vin),
                        time_since_bmw,
                        last_pred,
                    )
            return last_pred

        # No predicted value yet - use BMW SOC directly if available
        return bmw_soc

    def is_charging(self, vin: str) -> bool:
        """Check if vehicle is currently charging.

        Args:
            vin: Vehicle identification number

        Returns:
            True if charging, False otherwise
        """
        return self._is_charging.get(vin, False)

    def prediction_reached_ceiling(self, vin: str) -> bool:
        """Whether the prediction for this charge has run into its ceiling.

        The prediction is capped at the charge target, so sitting on it means the
        energy modelled since the anchor already fills the battery to where this
        charge was meant to stop. A full charge is shown at 99% until BMW
        reports 100%, so the energy modelled is what counts here.
        """
        session = self._sessions.get(vin)
        if session is None or not self._is_charging.get(vin, False):
            return False
        ceiling = self._ceiling(session)
        if session.last_predicted_soc >= ceiling:
            return True
        # Below the hold the model cannot have reached the ceiling either.
        if session.last_predicted_soc < self._model_ceiling(session) or session.battery_capacity_kwh <= 0:
            return False
        return self._modelled_soc(vin, session)[0] >= ceiling

    def _ceiling(self, session: ChargingSession) -> float:
        """Where this charge is meant to stop."""
        return session.target_soc if session.target_soc else self.MAX_SOC

    def _model_ceiling(self, session: ChargingSession) -> float:
        """Highest SOC the energy model may report without BMW confirming it."""
        return min(self._ceiling(session), self.MODEL_MAX_SOC)

    def get_charging_method(self, vin: str) -> str | None:
        """Get current charging method for vehicle.

        Args:
            vin: Vehicle identification number

        Returns:
            "AC", "DC", or None if not charging / unknown
        """
        return self._charging_method.get(vin)

    def has_active_session(self, vin: str) -> bool:
        """Check if vehicle has an active prediction session.

        Args:
            vin: Vehicle identification number

        Returns:
            True if active session exists
        """
        return vin in self._sessions

    def has_signaled_entity(self, vin: str) -> bool:
        """Check if predicted_soc entity was signaled for this VIN.

        Args:
            vin: Vehicle identification number

        Returns:
            True if entity creation was signaled
        """
        return vin in self._entity_signaled

    def signal_entity_created(self, vin: str) -> None:
        """Mark that predicted_soc entity was signaled for this VIN.

        Args:
            vin: Vehicle identification number
        """
        self._entity_signaled.add(vin)

    def cleanup_vin(self, vin: str) -> None:
        """Remove all tracking data for a VIN.

        Args:
            vin: Vehicle identification number
        """
        self._sessions.pop(vin, None)
        self._is_charging.pop(vin, None)
        self._last_predicted_soc.pop(vin, None)
        self._last_bmw_soc_update.pop(vin, None)
        self._entity_signaled.discard(vin)
        self._pending_sessions.pop(vin, None)
        self._is_phev.pop(vin, None)
        self._charging_method.pop(vin, None)
        self._last_local_power_update.pop(vin, None)
        # Note: We don't remove learned efficiency - that's persistent data

    def get_tracked_vins(self) -> set[str]:
        """Get all VINs with any tracking data.

        Returns:
            Set of VINs currently being tracked
        """
        return (
            set(self._sessions.keys())
            | set(self._is_charging.keys())
            | set(self._last_predicted_soc.keys())
            | set(self._last_bmw_soc_update.keys())
            | self._entity_signaled
            | set(self._pending_sessions.keys())
            | set(self._is_phev.keys())
            | set(self._last_local_power_update.keys())
        )

    def update_ac_charging_data(
        self,
        vin: str,
        voltage: float | None = None,
        current: float | None = None,
        phases: float | None = None,
        aux_power_kw: float | None = None,
    ) -> bool:
        """Update AC charging data and calculate power if voltage+current available.

        Returns:
            True if power was calculated and energy accumulation occurred
        """
        session = self._sessions.get(vin)
        if not session:
            return False

        # Store latest values
        if voltage is not None:
            session.last_voltage = voltage
        if current is not None:
            session.last_current = current
        if phases is not None:
            # A count BMW reported for this plug-in outranks anything inferred here.
            if int(phases) != session.phases and session.session_total_energy_kwh > 0:
                session.phases_changed_gross_kwh = session.session_gross_energy_kwh
            session.phases = int(phases)
            session.phases_source = PHASES_REPORTED
        if aux_power_kw is not None:
            session.last_aux_kw = aux_power_kw

        # Calculate power if we have both voltage and current
        power_kw = _calc_ac_power_kw(session)
        if power_kw is not None:
            # A fresh reading from the user's meter outranks this one, and the
            # heartbeat must keep replaying the meter's figure after it ages.
            last_local = self._last_local_power_update.get(vin)
            if last_local is None or time.time() - last_local > LOCAL_POWER_TTL_SECONDS:
                session.power_is_reported = False
            _LOGGER.debug(
                "Calculated AC power for %s: %.2f kW (%.1fV × %.1fA, %d phases)",
                redact_vin(vin),
                power_kw,
                session.last_voltage,
                session.last_current,
                session.phases,
            )
            self.update_power_reading(vin, power_kw, aux_power_kw or 0.0)
            return True

        return False

    def periodic_update_all(self) -> list[str]:
        """Periodic update for all charging sessions (called every 30s).

        Recalculates power from last known AC voltage/current and accumulates
        energy. Falls back to cached last_power_kw for sessions without V×A
        (e.g. AC vehicles that only report charging.power). DC is excluded
        from the cached fallback because its power tapers naturally and
        replaying a stale value would overestimate energy.

        Returns:
            List of VINs that had their prediction updated
        """
        updated_vins = []

        for vin, session in list(self._sessions.items()):
            if not session:
                continue

            # Path 1: live V×A (AC sessions only). DC is excluded because a
            # session that flipped AC → DC mid-life can carry stale V×A and
            # _calc_ac_power_kw would compute a meaningless number for it.
            if session.charging_method != "DC" and not session.power_is_reported:
                power_kw = _calc_ac_power_kw(session)
                if power_kw is not None:
                    self.update_power_reading(vin, power_kw, aux_power_kw=session.last_aux_kw)
                    updated_vins.append(vin)
                    continue

            # Path 2: cached last_power_kw fallback for AC sessions without V×A.
            if session.last_power_kw > 0 and session.charging_method != "DC":
                self.update_power_reading(vin, session.last_power_kw, aux_power_kw=session.last_aux_kw)
                updated_vins.append(vin)

        # Periodic save: every 10 updates (~300s at 30s interval)
        # Uses save-only callback (no sensor dispatch — no learning happened here)
        save_cb = self._on_save or self._on_learning_updated
        if updated_vins and save_cb:
            self._periodic_save_counter += 1
            if self._periodic_save_counter >= 10:
                self._periodic_save_counter = 0
                save_cb()

        return updated_vins

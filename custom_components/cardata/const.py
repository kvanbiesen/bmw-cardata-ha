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

"""Constants for the BMW CarData integration."""

from collections.abc import Container

DOMAIN = "cardata"

# Individual descriptor constants (used across 3+ files)
DESC_SOC_HEADER = "vehicle.drivetrain.batteryManagement.header"
DESC_MAX_ENERGY = "vehicle.drivetrain.batteryManagement.maxEnergy"
DESC_BATTERY_SIZE_MAX = "vehicle.drivetrain.batteryManagement.batterySizeMax"
DESC_CHARGING_AC_VOLTAGE = "vehicle.drivetrain.electricEngine.charging.acVoltage"
DESC_CHARGING_AC_AMPERE = "vehicle.drivetrain.electricEngine.charging.acAmpere"
DESC_CHARGING_PHASES = "vehicle.drivetrain.electricEngine.charging.phaseNumber"
DESC_CHARGING_STATUS = "vehicle.drivetrain.electricEngine.charging.status"
DESC_CHARGING_LEVEL = "vehicle.drivetrain.electricEngine.charging.level"
DESC_CHARGING_POWER = "vehicle.powertrain.electric.battery.charging.power"
DESC_CHARGING_TIME_REMAINING = "vehicle.drivetrain.electricEngine.charging.timeRemaining"
DESC_REMAINING_FUEL = "vehicle.drivetrain.fuelSystem.remainingFuel"
DESC_FUEL_LEVEL = "vehicle.drivetrain.fuelSystem.level"
DESC_TRAVELLED_DISTANCE = "vehicle.vehicle.travelledDistance"
DESC_CONDITION_BASED_SERVICES = "vehicle.status.conditionBasedServices"
DESC_FAULT_MEMORY = "vehicle.electronicControlUnit.diagnosticTroubleCodes.raw"
DESC_TRIP_HVSOC = "vehicle.trip.segment.end.drivetrain.batteryManagement.hvSoc"
DESC_TRIP_END_TIME = "vehicle.trip.segment.end.time"
DESC_SOC_DISPLAYED = "vehicle.powertrain.electric.battery.stateOfCharge.displayed"
DESC_SOC_TARGET = "vehicle.powertrain.electric.battery.stateOfCharge.target"
DESC_AVG_ELECTRIC_CONSUMPTION = "vehicle.drivetrain.avgElectricRangeConsumption"
DESC_BATTERY_12V_VOLTAGE = "vehicle.electricalSystem.battery.voltage"
DESC_BATTERY_12V_SOC = "vehicle.electricalSystem.battery.stateOfCharge"
DESC_BATTERY_12V_SOC_PLAUSIBILITY = "vehicle.electricalSystem.battery.stateOfChargePlausibility"
DESC_HVS_MAX_ENERGY = "vehicle.drivetrain.electricEngine.hvsMaxEnergyAbsolute"
DESC_ENERGY_TO_FULL_CHARGE = "vehicle.drivetrain.electricEngine.charging.smeEnergyDeltaFullyCharged"


# Lifetime counters BMW keeps for OBFCM reporting, in grid energy and in fuel.
# They only ever climb, which is what makes them a cumulative total.
DESC_GRID_ENERGY_TOTAL = "vehicle.drivetrain.electricEngine.charging.consumptionOverLifeTime.overall.gridEnergy"
DESC_GRID_ENERGY_ENGINE_ON = "vehicle.drivetrain.electricEngine.charging.consumptionOverLifeTime.engineOn.gridEnergy"
DESC_GRID_ENERGY_ENGINE_OFF = "vehicle.drivetrain.electricEngine.charging.consumptionOverLifeTime.engineOff.gridEnergy"
DESC_FUEL_CONSUMED_TOTAL = "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.overall.fuel"
DESC_FUEL_CONSUMED_CHARGE_DEPLETING = "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.inChargeDepleting.fuel"
DESC_FUEL_CONSUMED_CHARGE_INCREASING = "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.inChargeIncreasing.fuel"
# EU OBFCM reference distances: km driven electrically (engine-off) and
# with engine assistance (engine-on) in charge-depleting mode, plus the
# total charge-increasing and overall reference distances. PHEV-only fields;
# BEVs/CONV receive empty values, not an API error.
DESC_OBFCM_DIST_DEPLETING_ENGINE_OFF = (
    "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.inChargeDepleting.referenceDistanceEngineOff"
)
DESC_OBFCM_DIST_DEPLETING_ENGINE_ON = (
    "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.inChargeDepleting.referenceDistanceEngineOn"
)
DESC_OBFCM_DIST_INCREASING = (
    "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.inChargeIncreasing.referenceDistance"
)
DESC_OBFCM_DIST_OVERALL = "vehicle.drivetrain.fuelSystem.consumptionOverLifeTime.overall.referenceDistance"

# Engine-state/charge-mode segmented OBFCM fields: only meaningful on a PHEV.
# A non-PHEV reports -5 for these rather than omitting them (issue: 120i,
# a CONV car, saw -5 on all five fuel/distance ones below).
OBFCM_PHEV_ONLY_DESCRIPTORS = frozenset(
    {
        DESC_GRID_ENERGY_ENGINE_ON,
        DESC_GRID_ENERGY_ENGINE_OFF,
        DESC_FUEL_CONSUMED_CHARGE_DEPLETING,
        DESC_FUEL_CONSUMED_CHARGE_INCREASING,
        DESC_OBFCM_DIST_DEPLETING_ENGINE_OFF,
        DESC_OBFCM_DIST_DEPLETING_ENGINE_ON,
        DESC_OBFCM_DIST_INCREASING,
        DESC_OBFCM_DIST_OVERALL,
    }
)

# Ranges BMW's own data catalogue declares for a descriptor. A value outside
# one of these is not a reading, it is a placeholder: every Neue Klasse car
# seen so far reports the same 2777774 kWh/100km average consumption against
# a documented 0-100 kWh/100km. Numbers outside the declared range are
# dropped rather than shown.
DESCRIPTOR_VALUE_LIMITS: dict[str, tuple[float, float]] = {
    DESC_AVG_ELECTRIC_CONSUMPTION: (0.0, 100.0),
    **{descriptor: (0.0, float("inf")) for descriptor in OBFCM_PHEV_ONLY_DESCRIPTORS},
}

# Charge port descriptors, used to tell one plug-in apart from the next
DESC_CHARGING_PORT_STATUS = "vehicle.body.chargingPort.status"
DESC_CHARGING_PORT_PLUGGED = "vehicle.powertrain.tractionBattery.charging.port.anyPosition.isPlugged"
DESC_CHARGING_PORT_PLUG_EVENT = "vehicle.body.chargingPort.plugEventId"

# Lock acquisition timeout (seconds) — used for connect, credential, and token refresh locks
LOCK_ACQUIRE_TIMEOUT = 60.0

# Location descriptors
LOCATION_LATITUDE_DESCRIPTOR = "vehicle.cabin.infotainment.navigation.currentLocation.latitude"
LOCATION_LONGITUDE_DESCRIPTOR = "vehicle.cabin.infotainment.navigation.currentLocation.longitude"
LOCATION_HEADING_DESCRIPTOR = "vehicle.cabin.infotainment.navigation.currentLocation.heading"
LOCATION_ALTITUDE_DESCRIPTOR = "vehicle.cabin.infotainment.navigation.currentLocation.altitude"
LOCATION_DESCRIPTORS = (
    LOCATION_LATITUDE_DESCRIPTOR,
    LOCATION_LONGITUDE_DESCRIPTOR,
    LOCATION_HEADING_DESCRIPTOR,
    LOCATION_ALTITUDE_DESCRIPTOR,
)

CABIN_WINDOW_STATUS_DESCRIPTORS = (
    "vehicle.cabin.window.row1.driver.status",
    "vehicle.cabin.window.row1.passenger.status",
    "vehicle.cabin.window.row2.driver.status",
    "vehicle.cabin.window.row2.passenger.status",
)

# Windows and the sunroof report an enum string, so they land on the sensor
# platform. The binary sensor platform derives an open/closed entity from each
# one and the string sensor steps out of the way.
OPENING_STATUS_DESCRIPTORS = CABIN_WINDOW_STATUS_DESCRIPTORS + ("vehicle.cabin.sunroof.status",)

# Window descriptors for sensor icons
WINDOW_DESCRIPTORS = CABIN_WINDOW_STATUS_DESCRIPTORS + ("vehicle.body.trunk.window.isOpen",)

# Battery descriptors for device class detection
BATTERY_DESCRIPTORS = {
    DESC_SOC_HEADER,
    DESC_SOC_DISPLAYED,
    DESC_CHARGING_LEVEL,
    "vehicle.powertrain.electric.battery.stateOfCharge.target",
    DESC_TRIP_HVSOC,
}

# Predicted SOC sensor (calculated during charging)
PREDICTED_SOC_DESCRIPTOR = "vehicle.predicted_soc"

# Magic SOC sensor (driving consumption prediction)
MAGIC_SOC_DESCRIPTOR = "vehicle.magic_soc"

# Cumulative grid energy counter built from the charging session history
CHARGING_ENERGY_DESCRIPTOR = "charging_history_energy"

# Manual battery capacity (user input, takes priority over automatic detection)
MANUAL_CAPACITY_DESCRIPTOR = "vehicle.manual_battery_capacity"

# Manual tank capacity (user input, for computing fuel level percentage)
MANUAL_TANK_CAPACITY_DESCRIPTOR = "vehicle.manual_tank_capacity"

DEFAULT_SCOPE = "authenticate_user openid cardata:api:read cardata:streaming:read"
DEVICE_CODE_URL = "https://customer.bmwgroup.com/gcdm/oauth/device/code"
TOKEN_URL = "https://customer.bmwgroup.com/gcdm/oauth/token"
API_BASE_URL = "https://api-cardata.bmwgroup.com"
API_VERSION = "v1"
BASIC_DATA_ENDPOINT = "/customers/vehicles/{vin}/basicData"
DEFAULT_STREAM_HOST = "customer.streaming-cardata.bmwgroup.com"
DEFAULT_STREAM_PORT = 9000
# How often to refresh the auth tokens in seconds
DEFAULT_REFRESH_INTERVAL = 45 * 60
MQTT_KEEPALIVE = 30
DEBUG_LOG = False
DIAGNOSTIC_LOG_INTERVAL = 30  # How often we print stream logs in seconds
BOOTSTRAP_COMPLETE = "bootstrap_complete"
# Telematic polling budget — target ~24 scheduled API polls/day, leaving headroom
# for bootstrap, trip-end events, etc. within BMW's 50-call daily quota.
# The daily fetches (the service schedule, plus charging history and tyre
# diagnosis when enabled) reduce the polling budget to keep total calls constant.
TARGET_DAILY_POLLS = 24
HTTP_TIMEOUT = 30  # Timeout for HTTP API requests in seconds
DEFAULT_TRIP_POLL_COOLDOWN_MINUTES = 10  # Default cooldown between trip-end polls
# How long to wait after a charge starts before asking the API for the phase
# count, when the vehicle did not report one.  The poll is answered from BMW's
# own snapshot of the vehicle, which lags the transition by a few seconds; one
# that overtook it would write the state from before the charge over the live
# one and end the session that just started.
PHASE_POLL_DELAY_SECONDS = 60
# Least time between two phase count polls for the same vehicle. The poll is
# asked for once per charge that starts without a count, so this only matters to
# a wallbox that starts and stops on solar surplus: without it, such a wallbox
# would spend the daily quota one short charge at a time.
PHASE_POLL_COOLDOWN_SECONDS = 3600
# Least time between two polls asking whether a charge that ought to be over
# has in fact ended. One is asked for per charge, so this only matters to a
# wallbox that starts and stops on solar surplus.
CHARGE_END_POLL_COOLDOWN_SECONDS = 3600
# How far ahead of the charging status a phase count may be stamped and still
# describe that charge. Descriptors from one event can carry timestamps a moment
# apart, and a count judged stale costs an API poll that asks BMW what the
# vehicle already said. Only counts above one get the lead: the reset BMW leaves
# at the end of a charge is always one phase, so nothing reading higher can be
# that reset, whatever its timestamp.
PHASE_COUNT_LEAD_SECONDS = 10
VEHICLE_METADATA = "vehicle_metadata"
OPTION_MQTT_KEEPALIVE = "mqtt_keepalive"
OPTION_DEBUG_LOG = "debug_log"

# Custom MQTT broker options
OPTION_CUSTOM_MQTT_ENABLED = "custom_mqtt_enabled"
OPTION_CUSTOM_MQTT_HOST = "custom_mqtt_host"
OPTION_CUSTOM_MQTT_PORT = "custom_mqtt_port"
OPTION_CUSTOM_MQTT_USERNAME = "custom_mqtt_username"
OPTION_CUSTOM_MQTT_PASSWORD = "custom_mqtt_password"
OPTION_CUSTOM_MQTT_TLS = "custom_mqtt_tls"  # "off", "tls", "tls_insecure"
OPTION_CUSTOM_MQTT_TOPIC_PREFIX = "custom_mqtt_topic_prefix"
DEFAULT_CUSTOM_MQTT_PORT = 1883
DEFAULT_CUSTOM_MQTT_TOPIC_PREFIX = "bmw/"
OPTION_DIAGNOSTIC_INTERVAL = "diagnostic_log_interval"
OPTION_ENABLE_MAGIC_SOC = "enable_magic_soc"
OPTION_ENABLE_CHARGING_HISTORY = "enable_charging_history"
OPTION_ENABLE_TYRE_DIAGNOSIS = "enable_tyre_diagnosis"
OPTION_ENABLE_TRIP_POLL = "enable_trip_end_polling"
OPTION_TRIP_POLL_COOLDOWN = "trip_poll_cooldown_minutes"
OPTION_ENABLE_EXTERNAL_POWER = "enable_external_power_injection"

# Freshness window for externally injected charging power. While a local
# injection has arrived within this many seconds, BMW-sourced V×A and
# charging.power updates are suppressed so they do not overwrite the user's
# meter data with stale BMW values.
LOCAL_POWER_TTL_SECONDS = 120

# Error message constants (for consistent error detection)
ERR_TOKEN_REFRESH_IN_PROGRESS = "Token refresh already in progress"

# Container Management
HV_BATTERY_CONTAINER_NAME = "BMW CarData HV Battery"
HV_BATTERY_CONTAINER_PURPOSE = "High voltage battery telemetry"
HV_BATTERY_DESCRIPTORS = [
    # Current high-voltage battery state of charge
    DESC_SOC_HEADER,
    DESC_CHARGING_AC_AMPERE,
    DESC_CHARGING_AC_VOLTAGE,
    "vehicle.powertrain.electric.battery.preconditioning.automaticMode.statusFeedback",
    "vehicle.vehicle.avgAuxPower",
    "vehicle.powertrain.tractionBattery.charging.port.anyPosition.flap.isOpen",
    DESC_CHARGING_PORT_PLUGGED,
    "vehicle.drivetrain.electricEngine.charging.timeToFullyCharged",
    "vehicle.powertrain.electric.battery.charging.acLimit.selected",
    "vehicle.drivetrain.electricEngine.charging.method",
    "vehicle.drivetrain.electricEngine.charging.profile.mode",
    DESC_CHARGING_PORT_PLUG_EVENT,
    DESC_CHARGING_PHASES,
    DESC_TRIP_HVSOC,
    "vehicle.trip.segment.accumulated.drivetrain.electricEngine.recuperationTotal",
    "vehicle.drivetrain.electricEngine.remainingElectricRange",
    DESC_CHARGING_TIME_REMAINING,
    "vehicle.drivetrain.electricEngine.charging.hvStatus",
    "vehicle.drivetrain.electricEngine.charging.lastChargingReason",
    "vehicle.drivetrain.electricEngine.charging.lastChargingResult",
    "vehicle.powertrain.electric.battery.preconditioning.manualMode.statusFeedback",
    "vehicle.drivetrain.electricEngine.charging.reasonChargingEnd",
    "vehicle.powertrain.electric.battery.stateOfCharge.target",
    DESC_SOC_DISPLAYED,
    "vehicle.body.chargingPort.lockedStatus",
    DESC_CHARGING_LEVEL,
    "vehicle.powertrain.electric.battery.stateOfHealth.displayed",
    "vehicle.vehicleIdentification.basicVehicleData",
    DESC_BATTERY_SIZE_MAX,
    DESC_MAX_ENERGY,
    DESC_CHARGING_POWER,
    DESC_CHARGING_STATUS,
    # API fallback for vehicles where MQTT goes silent on the odometer
    # descriptor (issue #377). Mileage previously only arrived via MQTT.
    DESC_TRAVELLED_DISTANCE,
    # Fuel/tank descriptors so conventional and hybrid vehicles (driveTrain
    # CONV/PHEV) also get an API fallback, not just BEV battery data.
    # Without these, BMW never returns fuel data via telematicData polling
    # since the request is scoped to this container's descriptor list.
    DESC_FUEL_LEVEL,
    DESC_REMAINING_FUEL,
    DESC_BATTERY_12V_VOLTAGE,
    DESC_BATTERY_12V_SOC,
    DESC_BATTERY_12V_SOC_PLAUSIBILITY,
    # Tyre pressures and targets. The API returns them but BMW never streams
    # them over MQTT, so without these the vehicle card's Tires tile stays empty.
    "vehicle.chassis.axle.row1.wheel.left.tire.pressure",
    "vehicle.chassis.axle.row1.wheel.left.tire.pressureTarget",
    "vehicle.chassis.axle.row1.wheel.right.tire.pressure",
    "vehicle.chassis.axle.row1.wheel.right.tire.pressureTarget",
    "vehicle.chassis.axle.row2.wheel.left.tire.pressure",
    "vehicle.chassis.axle.row2.wheel.left.tire.pressureTarget",
    "vehicle.chassis.axle.row2.wheel.right.tire.pressure",
    "vehicle.chassis.axle.row2.wheel.right.tire.pressureTarget",
    # Door lock state (the vehicle card's lock indicator), alarm arming state,
    # and the last trip's end time and odometer. Like the tyres, these come from
    # the API, not MQTT — without them BMW only streams the initial "unarmed"
    # state on connect and never pushes updates when the alarm arms.
    "vehicle.cabin.door.lock.status",
    "vehicle.vehicle.antiTheftAlarmSystem.alarm.armStatus",
    "vehicle.vehicle.antiTheftAlarmSystem.alarm.isOn",
    DESC_TRIP_END_TIME,
    "vehicle.trip.segment.end.travelledDistance",
    # GPS location as a REST fallback for vehicles whose BMW MQTT stream never
    # pushes location data (issue: device_tracker shows "unknown"). The coordinator
    # already processes these descriptors from MQTT; adding them here makes the
    # 90-minute telematic poll also serve as a fallback when streaming is silent.
    LOCATION_LATITUDE_DESCRIPTOR,
    LOCATION_LONGITUDE_DESCRIPTOR,
    LOCATION_HEADING_DESCRIPTOR,
    # DESC_CONDITION_BASED_SERVICES is deliberately left out and read from
    # CBS_CONTAINER_DESCRIPTORS instead, see there.
    # Workshop fault memory (XML list of stored codes per control unit),
    # reported as a count by fault_memory.py.
    DESC_FAULT_MEMORY,
    # EU OBFCM lifetime counters (PHEV only). Fuel consumed and reference
    # distances in charge-depleting / charge-increasing / overall modes.
    # BEV and CONV vehicles receive empty values for these; they do not
    # cause the request to fail. The sensor_helpers.py already maps the
    # three fuel descriptors; the reference distances are new here.
    DESC_FUEL_CONSUMED_TOTAL,
    DESC_FUEL_CONSUMED_CHARGE_DEPLETING,
    DESC_FUEL_CONSUMED_CHARGE_INCREASING,
    DESC_OBFCM_DIST_DEPLETING_ENGINE_OFF,
    DESC_OBFCM_DIST_DEPLETING_ENGINE_ON,
    DESC_OBFCM_DIST_INCREASING,
    DESC_OBFCM_DIST_OVERALL,
]

# Condition Based Services (the service schedule, one entry per item) come from
# a container of their own, read once a day. In 5.3.0 they sat in the polled
# container, and on 20 October 2026 every telematicData request on it failed
# with CU-400, which stopped every API value. The same request answers again
# since, but a failure here now only leaves the service items as they were.
# These descriptors are the set that answered when it was checked against the
# API on 10 and 23 October 2026.
CBS_CONTAINER_NAME = "BMW CarData Service Schedule"
CBS_CONTAINER_PURPOSE = "Condition based services"
CBS_CONTAINER_DESCRIPTORS = [
    DESC_CONDITION_BASED_SERVICES,
    "vehicle.status.conditionBasedServicesCount",
    "vehicle.status.conditionBasedServicesAverageDistancePerDay",
    "vehicle.status.serviceDistance.next",
    "vehicle.status.serviceDistance.yellow",
    "vehicle.status.serviceTime.yellow",
    "vehicle.status.serviceTime.inspectionDateLegal",
    "vehicle.status.serviceTime.hUandAuServiceYellow",
    DESC_TRAVELLED_DISTANCE,
]
# Entry data keys for that container and for the last read of each VIN. The
# read time is stored so that a restart does not spend a call on it again.
CBS_CONTAINER_ID_KEY = "cbs_container_id"
CBS_CONTAINER_SIGNATURE_KEY = "cbs_descriptor_signature"
CBS_LAST_FETCH_KEY = "cbs_last_fetch"
# When the optional daily fetches were last asked for, per VIN, kept across restarts
CHARGING_HISTORY_LAST_FETCH_KEY = "charging_history_last_fetch"
TYRE_DIAGNOSIS_LAST_FETCH_KEY = "tyre_diagnosis_last_fetch"
# Unix time of the last successful telematic poll per VIN, kept across restarts
LAST_POLL_BY_VIN_KEY = "last_poll_by_vin"
# Unix time of the last HV container create that failed, kept across restarts,
# and how long the automatic attempts wait after one
HV_CONTAINER_CREATE_FAILED_KEY = "hv_container_create_failed_at"
HV_CONTAINER_CREATE_RETRY_SECONDS = 3600

# The string sensor already owns "{vin}_{descriptor}", and frontend_cards maps a
# unique_id to an entity_id without looking at the domain, so a shared id would
# hand the vehicle card's window lookups to the binary sensor.
OPENING_UNIQUE_ID_SUFFIX = "_open"

# Minimum number of telemetry descriptors required to consider a vehicle as "real"
# Vehicles with fewer descriptors are likely "ghost" cars from family sharing with limited access
MIN_TELEMETRY_DESCRIPTORS = 5

# SOC Learning parameters
# Default DC charging efficiency (used before learning)
DEFAULT_DC_EFFICIENCY = 0.93
# Learning rate for Exponential Moving Average (0.2 = 20% new, 80% old)
LEARNING_RATE = 0.2
# Minimum SOC gain required to learn from a session (percentage)
MIN_LEARNING_SOC_GAIN = 5.0
# Share of a session's energy that may have been integrated under a phase count
# the session later corrected, before its efficiency stops being worth learning
# from.  A count arriving a minute into a three hour charge misattributes almost
# nothing and should not cost the session.
MAX_MISATTRIBUTED_ENERGY_SHARE = 0.05
# Valid efficiency bounds - reject outliers outside this range
MIN_VALID_EFFICIENCY = 0.40
MAX_VALID_EFFICIENCY = 0.98
# Tolerance for matching target SOC (percentage) - if within this, finalize immediately
TARGET_SOC_TOLERANCE = 2.0
# Grace period for BMW SOC update after charge ends (minutes)
DC_SESSION_FINALIZE_MINUTES = 5.0
AC_SESSION_FINALIZE_MINUTES = 15.0
# Storage key and version for learned efficiency data
SOC_LEARNING_STORAGE_KEY = "cardata.soc_learning"
SOC_LEARNING_STORAGE_VERSION = 2
# Maximum gap between energy readings before skipping integration (seconds)
MAX_ENERGY_GAP_SECONDS = 600

# Driving consumption learning parameters
DEFAULT_CONSUMPTION_KWH_PER_KM = 0.21  # BMW BEV fleet average
MIN_VALID_CONSUMPTION = 0.10
MAX_VALID_CONSUMPTION = 0.40
MIN_LEARNING_TRIP_DISTANCE_KM = 5.0
MIN_LEARNING_SOC_DROP = 2.0
DRIVING_SOC_CONTINUITY_SECONDS = 300  # 5 min window for isMoving flap tolerance
DRIVING_SESSION_MAX_AGE_SECONDS = 4 * 60 * 60  # 4 hours
GPS_MAX_STEP_DISTANCE_M = 2000  # Max single GPS step (m) — reject jumps after tunnel/lost signal
REFERENCE_LEARNING_TRIP_KM = 30.0  # Reference distance for weighting learning: short trips contribute less

# Model-to-consumption mapping (kWh/km, real-world averages)
# Keys matched by prefix against modelName/series, longest match first
DEFAULT_CONSUMPTION_BY_MODEL: dict[str, float] = {
    # iX1 family (WLTP ~15.4-18.1)
    "iX1 xDrive30": 0.18,
    "iX1": 0.17,
    # iX2 family (WLTP ~15.6-17.7)
    "iX2 xDrive30": 0.18,
    "iX2": 0.17,
    # iX3 NK/NA5 (WLTP ~17.5-19.5)
    "iX3 50 xDrive": 0.19,
    # iX3 (old G08: WLTP ~18.5-18.9)
    "iX3": 0.20,
    # iX family (WLTP ~19.3-24.7)
    "iX M60": 0.24,
    "iX xDrive60": 0.21,
    "iX xDrive50": 0.22,
    "iX xDrive40": 0.22,
    "iX": 0.22,
    # i4 family (WLTP ~15.1-22.5)
    "i4 M50": 0.21,
    "i4 eDrive40": 0.18,
    "i4 eDrive35": 0.17,
    "i4": 0.18,
    # i5 family (WLTP ~15.1-20.6)
    "i5 M60": 0.20,
    "i5 eDrive40": 0.18,
    "i5 xDrive40": 0.18,
    "i5": 0.18,
    # i7 family (WLTP ~18.4-23.8)
    "i7 M70": 0.23,
    "i7 xDrive60": 0.21,
    "i7 eDrive50": 0.20,
    "i7": 0.21,
}

# Model-based default battery capacities (usable kWh, not gross)
DEFAULT_CAPACITY_BY_MODEL: dict[str, float] = {
    # iX1 family
    "iX1 xDrive30": 64.7,
    "iX1": 64.7,
    # iX2 family
    "iX2 xDrive30": 64.7,
    "iX2": 64.7,
    # iX3 NK/NA5
    "iX3 50 xDrive": 109.0,
    # iX3 (G08)
    "iX3": 74.0,
    # iX family
    "iX M60": 105.2,
    "iX xDrive60": 105.2,
    "iX xDrive50": 105.2,
    "iX xDrive40": 71.0,
    "iX": 76.6,
    # i4 family
    "i4 M50": 80.7,
    "i4 eDrive40": 80.7,
    "i4 eDrive35": 59.4,
    "i4": 80.7,
    # i5 family
    "i5 M60": 81.2,
    "i5 eDrive40": 81.2,
    "i5 xDrive40": 81.2,
    "i5": 81.2,
    # i7 family
    "i7 M70": 101.7,
    "i7 xDrive60": 101.7,
    "i7 eDrive50": 101.7,
    "i7": 101.7,
}

# Daily fetch interval (service schedule, charging history, tyre diagnosis)
DAILY_FETCH_INTERVAL = 86400  # 24 hours

# Key for storing deduplicated allowed VINs in entry data
ALLOWED_VINS_KEY = "allowed_vins"


def vehicle_removed_signal(entry_id: str) -> str:
    """Return the signal sent when the user deletes one of an entry's vehicle devices."""
    return f"{DOMAIN}_{entry_id}_vehicle_removed"


def has_hv_battery(vehicle_state: Container[str]) -> bool:
    """Return True when a vehicle reports a high voltage battery.

    Neue Klasse cars never send `batteryManagement.header`, so looking for that
    descriptor on its own misses them. They report `stateOfCharge.displayed`
    instead, which is why both count. It lives here rather than in `utils` so
    that module keeps its standalone import, which the fuzz harnesses rely on.
    """
    return DESC_SOC_HEADER in vehicle_state or DESC_SOC_DISPLAYED in vehicle_state

/* BMW CarData Lovelace card
 * - Vehicle selector via backend websocket
 * - Visual style inspired by Vehicle Status Card layout
 * - Works for any selected vehicle (not tied to a specific model)
 * - Configurable sections
 */

const WS_TYPE = "cardata/vehicle_cards";
const CARD_TAG = "bmw-cardata-vehicle-card";
const CACHE_MS = 30_000;
const CARD_SIZE_UNIT_PX = 50;
const MAP_HEIGHT_DEFAULT = 120;
const MAP_HOURS_DEFAULT = 24;

const ensureCustomCardsArray = () => {
  window.customCards = window.customCards || [];
  return window.customCards;
};

const boolConfig = (cfg, key, fallback) => {
  const raw = cfg?.[key];
  return typeof raw === "boolean" ? raw : fallback;
};

const normalizeState = (stateObj) => {
  const raw = stateObj?.state;
  if (raw === undefined || raw === null) return "";
  if (raw === "unknown" || raw === "unavailable") return "";
  return String(raw).trim().toLowerCase();
};

// "unlocked" contains "locked", so the unlock check has to come first.
const doorsSecured = (state) =>
  !state.includes("unlock") && (state.includes("closed") || state.includes("locked") || state.includes("secured"));

// CHARGINGPAUSED contains "charging" but is not charging, as for the backend.
const CHARGING_INACTIVE_STATES = new Set(["nocharging", "chargingended", "chargingerror", "chargingpaused"]);
const isChargingActive = (state) =>
  !CHARGING_INACTIVE_STATES.has(state) &&
  (state.includes("charging") || state.includes("vehicle2grid") || state === "v2g");

const formatState = (stateObj, hass) => {
  if (!stateObj) return "—";
  const state = stateObj.state;
  if (state === "unknown" || state === "unavailable") return "—";
  if (hass?.formatEntityState) return hass.formatEntityState(stateObj);
  const unit = stateObj.attributes?.unit_of_measurement;
  return unit ? `${state} ${unit}` : `${state}`;
};

const toNumberOrZero = (stateObj) => {
  const state = normalizeState(stateObj);
  if (!state) return 0;
  const parsed = Number(state);
  return Number.isFinite(parsed) ? parsed : 0;
};

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

const mapHeightConfig = (cfg) => {
  // Accept plain numbers as well as strings like "120px" - the GUI editor's
  // number selector only ever stores a bare number, but hand-written YAML
  // can easily include the "px" suffix shown in that field's UI label.
  const value = Number.parseFloat(cfg?.map_height);
  return Number.isFinite(value) && value > 0 ? value : MAP_HEIGHT_DEFAULT;
};

// 0 is valid: the map card then shows the current position and no history.
const mapHoursConfig = (cfg) => {
  const value = Number.parseFloat(cfg?.map_hours_to_show);
  return Number.isFinite(value) && value >= 0 ? value : MAP_HOURS_DEFAULT;
};

const cssColor = (value) => {
  const trimmed = typeof value === "string" ? value.trim() : "";
  return /^#[0-9a-fA-F]{3,8}$/.test(trimmed) ? trimmed : null;
};

const pickBarColor = (percent, normalColor, lowColor, threshold) => {
  const t = Number(threshold);
  if (lowColor && Number.isFinite(t) && percent < t) return lowColor;
  return normalColor;
};

const isOpenState = (stateObj) => {
  const state = normalizeState(stateObj);
  if (!state) return false;
  // A half open window reports INTERMEDIATE
  return state.includes("open") || state === "intermediate" || state === "on" || state === "true";
};

// Without a single window state the windows are unknown, not closed: a
// disabled or missing sensor must not read as an all clear.
const windowSummary = (stateObjs) => ({
  known: stateObjs.some((stateObj) => normalizeState(stateObj) !== ""),
  open: stateObjs.filter((stateObj) => isOpenState(stateObj)).length,
});

const isOnState = (stateObj) => {
  const state = normalizeState(stateObj);
  if (!state) return false;
  return state === "on" || state === "true" || state.includes("active");
};

const escapeHtml = (input) =>
  String(input ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");

const iconBadge = (icon, statusClass = "", entityId = "", title = "", customColor = null) => `
  <button class="indicator ${statusClass}" data-entity-id="${escapeHtml(entityId)}" title="${escapeHtml(title)}"${customColor ? ` style="--tile-color:${escapeHtml(customColor)};"` : ""}>
    <ha-ripple></ha-ripple>
    <ha-icon icon="${icon}"></ha-icon>
  </button>
`;

// One quick-info tile built from the same elements as the native tile card.
// The background button is the tap target for the row, the icon keeps its own.
const tileItem = ({ icon, label, value, entity, cls = "" }) => {
  const entityAttr = escapeHtml(entity || "");
  return `
  <ha-card class="tile-item${cls ? ` ${cls}` : ""}">
    <div class="tile-item-bg" role="button" tabindex="0" data-entity-id="${entityAttr}" title="${entityAttr}"><ha-ripple></ha-ripple></div>
    <div class="tile-item-content">
      <ha-tile-icon interactive data-entity-id="${entityAttr}"><ha-icon slot="icon" icon="${escapeHtml(icon)}"></ha-icon></ha-tile-icon>
      <ha-tile-info primary="${escapeHtml(label)}" secondary="${escapeHtml(value)}"></ha-tile-info>
    </div>
  </ha-card>`;
};

const tileGrid = (items) => `<div class="tile-grid">${items.map(tileItem).join("")}</div>`;

// Additional tiles can reference any Home Assistant entity, not only BMW entities.
const configuredAdditionalCards = (cfg) =>
  Array.isArray(cfg?.additional_cards)
    ? cfg.additional_cards.filter(
        (item) => item && typeof item.entity === "string" && item.entity.trim()
      )
    : [];

const additionalCardItems = (cfg, hass) =>
  configuredAdditionalCards(cfg).map((item) => {
    const entity = item.entity.trim();
    const stateObj = hass?.states?.[entity];
    const name = typeof item.name === "string" ? item.name.trim() : "";
    const icon = typeof item.icon === "string" ? item.icon.trim() : "";
    return {
      entity,
      label: name || stateObj?.attributes?.friendly_name || entity,
      icon: icon || stateObj?.attributes?.icon || "mdi:information-outline",
      value: formatState(stateObj, hass),
    };
  });

// Append extra tiles to the native tile grid, filling its last row first.
const tileGridWithAdditional = (nativeItems, additionalItems) =>
  tileGrid([...nativeItems, ...additionalItems]);

const hasUsableState = (stateObj) => {
  const state = normalizeState(stateObj);
  return state !== "";
};

const compactStateLabel = (stateObj, t) => {
  const state = normalizeState(stateObj);
  if (!state) return "—";
  const key = `state.${state}`;
  const translated = t(key);
  if (translated !== key) return translated;
  return state.replaceAll("_", " ").toUpperCase();
};

const firstDefined = (...values) => values.find((value) => value !== undefined && value !== null && value !== "");

const sanitizePlate = (raw) => {
  if (typeof raw !== "string") return "";
  return raw.trim().replace(/[^\p{L}\p{N}\s-]/gu, "").substring(0, 15).toUpperCase();
};

const DEFAULT_LANG = "en";

const TRANSLATIONS = {
  en: {
    location: "Location",
    location_unavailable: "Location unavailable",
    away: "Away",
    home: "Home",
    range: "Range",
    fuel: "Fuel",
    motion: "Motion",
    moving: "Moving",
    parked: "Parked",
    charging: "Charging",
    level: "Level",
    tires: "Tires",
    tire: "Tire",
    mileage: "Mileage",
    lease_remaining: "Lease remaining",
    monthly_budget: "Remaining/month",
    monthly_average: "Average/month",
    km_balance: "km balance",
    driven: "Driven",
    target_today: "Target today",
    total_distance: "Total allowance",
    lease_start: "Lease start",
    lease_end: "Lease end",
    projected_at_end: "Projected at end",
    cost_refund: "Cost / refund",
    excess_km: "Excess mileage",
    shortfall_km: "Under mileage",
    payment_due: "Additional payment",
    refund: "Refund",
    unit_days_short: "d",
    unit_months_short: "mo",
    doors_overall: "Doors overall",
    lock: "Lock",
    locked: "Locked",
    unlocked: "Unlocked",
    alarm: "Alarm",
    alarm_triggered: "Alarm: TRIGGERED",
    alarm_unavailable: "Alarm status unavailable",
    windows: "Windows",
    windows_closed: "closed",
    windows_open_count: "open",
    charging_active: "active",
    lights: "Lights",
    lights_on: "on",
    lights_off: "off",
    hood_tailgate_open: "Hood and tailgate open",
    hood_open: "Hood open",
    tailgate_open: "Tailgate open",
    hood_tailgate_closed: "Hood and tailgate: closed",
    total_range: "Total Range",
    ev: "EV",
    unknown: "unknown",
    select_vehicle: "Select a vehicle in the card editor.",
    vehicle_not_found: "Vehicle not found yet. Try again in a few seconds.",
    no_tracker: "No vehicle tracker entity available",
    tracker_unavailable: "Tracker entity unavailable",
    map_loading: "Loading map…",
    map_failed: "Unable to load Home Assistant map",
    "state.chargingactive": "Charging Active",
    "state.chargingended": "Charging Ended",
    "state.nocharging": "No Charging",
    "state.chargingpaused": "Charging Paused",
    "state.chargingerror": "Charging Error",
    "state.doorstiltcabin": "Cabin Doors Tilted",
    "state.doorsonly": "Doors Only",
    "state.secured": "Secured",
    "state.open": "Open",
    "state.closed": "Closed",
    "state.locked": "Locked",
    "state.unlocked": "Unlocked",
    "editor.device_id": "Vehicle",
    "editor.license_plate": "License plate (shown instead of VIN)",
    "editor.show_title": "Show vehicle name / card header",
    "editor.soc_source": "Battery level source",
    "editor.soc_soc": "BMW State of Charge (last known)",
    "editor.soc_predicted": "Predicted SOC (charging)",
    "editor.soc_magic": "Magic SOC (driving)",
    "editor.show_indicators": "Show indicator row",
    "editor.color_badge_alert": "Badge open/unlocked color (hex, e.g. #f44336 - blank for default)",
    "editor.color_badge_good": "Badge locked/closed color (hex, e.g. #4caf50 - blank for default)",
    "editor.show_range": "Show SOC and range bar",
    "editor.fuel_level_display": "Fuel level button value",
    "editor.fuel_level_percentage": "Percentage (%)",
    "editor.fuel_level_litres": "Litres (L)",
    "editor.color_ev": "Battery bar color (hex, e.g. #4caf50 - blank for default)",
    "editor.color_ev_low": "Battery bar color when low (hex - blank for default)",
    "editor.color_fuel": "Fuel bar color (hex, e.g. #ff9800 - blank for default)",
    "editor.color_fuel_low": "Fuel bar color when low (hex - blank for default)",
    "editor.low_threshold": "Low level threshold (%)",
    "editor.show_image": "Show vehicle image",
    "editor.image_crop_top": "Image crop top",
    "editor.image_crop_bottom": "Image crop bottom",
    "editor.image_zoom": "Image zoom",
    "editor.show_map": "Show mini map",
    "editor.map_height": "Mini map height",
    "editor.map_hours_to_show": "Mini map: hours of location history (0 = current position only)",
    "editor.show_buttons": "Show quick info buttons",
    "editor.quick_tiles": "Quick info tiles (order = display order)",
    "editor.leasing_entity": "Leasing sensor (optional)",
    "editor.leasing_tiles": "Leasing tiles (order = display order)",
    "editor.additional_cards": "Additional entity tiles",
    "editor.language": "Card language",
    "editor.lang_auto": "Auto (Home Assistant language)",
  },
  sv: {
    location: "Plats",
    location_unavailable: "Plats okänd",
    away: "Borta",
    home: "Hemma",
    range: "Räckvidd",
    fuel: "Bränsle",
    motion: "Rörelse",
    moving: "Kör",
    parked: "Parkerad",
    charging: "Laddning",
    level: "Nivå",
    tires: "Däck",
    tire: "Däck",
    mileage: "Mätarställning",
    lease_remaining: "Leasing återstående",
    monthly_budget: "Återstående/Månad",
    monthly_average: "Genomsnitt/Månad",
    km_balance: "km balans",
    driven: "Kört",
    target_today: "Dagens mål",
    total_distance: "Total kostnad",
    lease_start: "Leasing start",
    lease_end: "Leasing slut",
    projected_at_end: "Förväntat vid slut",
    cost_refund: "Kostnad / Återbäring",
    excess_km: "Övermil",
    shortfall_km: "Undermil",
    payment_due: "Ytterligare avgift",
    refund: "Återbäring",
    unit_days_short: "dag",
    unit_months_short: "mån",
    doors_overall: "Dörrar",
    lock: "Lås",
    locked: "Låst",
    unlocked: "Olåst",
    alarm: "Alarm",
    alarm_triggered: "Alarm: Utlöst",
    alarm_unavailable: "Alarm status saknas",
    windows: "Fönster",
    windows_closed: "stängd",
    windows_open_count: "öppen",
    charging_active: "aktiv",
    lights: "Belysning",
    lights_on: "på",
    lights_off: "av",
    hood_tailgate_open: "Huv och baklucka öppen",
    hood_open: "Huv öppen",
    tailgate_open: "Koffert öppen",
    hood_tailgate_closed: "Huv och baklucka stängd",
    total_range: "Total räckvidd",
    ev: "EV",
    unknown: "okänd",
    select_vehicle: "Välj ett fordon",
    vehicle_not_found: "Fordonet hittades ej. Försök igen om en stund.",
    no_tracker: "Ingen fordonsentitet hittades",
    tracker_unavailable: "Fordonsentitet otillgänglig",
    map_loading: "Laddar karta…",
    map_failed: "Kunde inte ladda Home Assistant kartan",
    "state.chargingactive": "Laddning Pågår",
    "state.chargingended": "Laddning Klar",
    "state.nocharging": "Laddar Ej",
    "state.chargingpaused": "Laddning Pausad",
    "state.chargingerror": "Laddning Fel",
    "state.doorstiltcabin": "Dörrar och Lutning",
    "state.doorsonly": "Endast Dörrar",
    "state.secured": "Säker",
    "state.open": "Öppen",
    "state.closed": "Stängd",
    "state.locked": "Låst",
    "state.unlocked": "Olåst",
    "editor.device_id": "Fordon",
    "editor.license_plate": "Registreringsnr. (Istället för VIN)",
    "editor.show_title": "Visa fordonsnamn / Kort huvud",
    "editor.soc_source": "Batteri nivå källa",
    "editor.soc_soc": "BMW Tillstånd Laddning (senaste)",
    "editor.soc_predicted": "Beräknad SOC (laddar)",
    "editor.soc_magic": "Magisk SOC (kör)",
    "editor.show_indicators": "Visa indikeringsrad",
    "editor.color_badge_alert": "Badge öppen/olåst färg (hex, t.ex. #f44336 - tom = standard)",
    "editor.color_badge_good": "Badge låst/stängd färg (hex, t.ex. #4caf50 - tom = standard)",
    "editor.show_range": "Visa SOC och räckviddsbar",
    "editor.fuel_level_display": "Värde på bränslenivåknappen",
    "editor.fuel_level_percentage": "Procent (%)",
    "editor.fuel_level_litres": "Liter (L)",
    "editor.color_ev": "Batteristapel färg (hex, t.ex. #4caf50 - tom = standard)",
    "editor.color_ev_low": "Batteristapel färg vid låg nivå (hex - tom = standard)",
    "editor.color_fuel": "Bränslestapel färg (hex, t.ex. #ff9800 - tom = standard)",
    "editor.color_fuel_low": "Bränslestapel färg vid låg nivå (hex - tom = standard)",
    "editor.low_threshold": "Tröskel för låg nivå (%)",
    "editor.show_image": "Visa fordonsbild",
    "editor.image_crop_top": "Bildbeskäring uppe",
    "editor.image_crop_bottom": "Bildbeskäring nere",
    "editor.image_zoom": "Bild zoom",
    "editor.show_map": "Visa minikarta",
    "editor.map_height": "Minikarta höjd",
    "editor.map_hours_to_show": "Minikarta: timmar positionshistorik (0 = endast aktuell position)",
    "editor.show_buttons": "Visa snabbinfoknappar",
    "editor.quick_tiles": "Snabbinfo-rutor (ordning = visningsordning)",
    "editor.leasing_entity": "Leasing sensor (frivillig)",
    "editor.leasing_tiles": "Leasing info (ordning = visningsordning)",
    "editor.additional_cards": "Extra entitetsrutor",
    "editor.language": "Kort språk",
    "editor.lang_auto": "Auto (Home Assistant språk)",
  },
  de: {
    location: "Standort",
    location_unavailable: "Standort nicht verfügbar",
    away: "Unterwegs",
    home: "Zuhause",
    range: "Reichweite",
    fuel: "Kraftstoff",
    motion: "Bewegung",
    moving: "In Fahrt",
    parked: "Geparkt",
    charging: "Laden",
    level: "Füllstand",
    tires: "Reifen",
    tire: "Reifen",
    mileage: "Kilometerstand",
    lease_remaining: "Leasing-Restlaufzeit",
    monthly_budget: "Restsaldo/Monat",
    monthly_average: "Schnitt/Monat",
    km_balance: "km-Saldo",
    driven: "Gefahren",
    target_today: "Soll heute",
    total_distance: "Gesamtkilometer",
    lease_start: "Leasingbeginn",
    lease_end: "Leasingende",
    projected_at_end: "Prognose Vertragsende",
    cost_refund: "Kosten / Erstattung",
    excess_km: "Mehrkilometer",
    shortfall_km: "Minderkilometer",
    payment_due: "Nachzahlung",
    refund: "Erstattung",
    unit_days_short: "T",
    unit_months_short: "Mon.",
    doors_overall: "Türen gesamt",
    lock: "Schloss",
    locked: "Verriegelt",
    unlocked: "Entriegelt",
    alarm: "Alarm",
    alarm_triggered: "Alarm: AUSGELÖST",
    alarm_unavailable: "Alarmstatus nicht verfügbar",
    windows: "Fenster",
    windows_closed: "geschlossen",
    windows_open_count: "offen",
    charging_active: "aktiv",
    lights: "Licht",
    lights_on: "an",
    lights_off: "aus",
    hood_tailgate_open: "Motorhaube und Heckklappe offen",
    hood_open: "Motorhaube offen",
    tailgate_open: "Heckklappe offen",
    hood_tailgate_closed: "Motorhaube und Heckklappe: geschlossen",
    total_range: "Gesamtreichweite",
    ev: "Elektro",
    unknown: "unbekannt",
    select_vehicle: "Wähle ein Fahrzeug im Karten-Editor.",
    vehicle_not_found: "Fahrzeug noch nicht gefunden. Versuch es in ein paar Sekunden erneut.",
    no_tracker: "Kein Fahrzeug-Tracker verfügbar",
    tracker_unavailable: "Tracker-Entität nicht verfügbar",
    map_loading: "Karte lädt…",
    map_failed: "Home-Assistant-Karte konnte nicht geladen werden",
    "state.chargingactive": "Lädt",
    "state.chargingended": "Laden beendet",
    "state.nocharging": "Lädt nicht",
    "state.chargingpaused": "Laden pausiert",
    "state.chargingerror": "Ladefehler",
    "state.doorstiltcabin": "Türen gekippt",
    "state.doorsonly": "Nur Türen",
    "state.secured": "Gesichert",
    "state.open": "Offen",
    "state.closed": "Geschlossen",
    "state.locked": "Verriegelt",
    "state.unlocked": "Entriegelt",
    "editor.device_id": "Fahrzeug",
    "editor.license_plate": "Kennzeichen (statt VIN angezeigt)",
    "editor.show_title": "Fahrzeugname / Kartentitel anzeigen",
    "editor.soc_source": "Quelle für Batteriestand",
    "editor.soc_soc": "BMW-Ladestand (zuletzt bekannt)",
    "editor.soc_predicted": "Prognostizierter Ladestand (beim Laden)",
    "editor.soc_magic": "Magic SOC (während der Fahrt)",
    "editor.show_indicators": "Statuszeile anzeigen",
    "editor.color_badge_alert": "Badge-Farbe offen/entriegelt (Hex, z.B. #f44336 - leer = Standard)",
    "editor.color_badge_good": "Badge-Farbe gesperrt/geschlossen (Hex, z.B. #4caf50 - leer = Standard)",
    "editor.show_range": "Ladestand- und Reichweitenbalken anzeigen",
    "editor.fuel_level_display": "Wert der Kraftstoffstand-Kachel",
    "editor.fuel_level_percentage": "Prozent (%)",
    "editor.fuel_level_litres": "Liter (L)",
    "editor.color_ev": "Batteriebalken-Farbe (Hex, z.B. #4caf50 - leer = Standard)",
    "editor.color_ev_low": "Batteriebalken-Farbe bei niedrigem Stand (Hex - leer = Standard)",
    "editor.color_fuel": "Kraftstoffbalken-Farbe (Hex, z.B. #ff9800 - leer = Standard)",
    "editor.color_fuel_low": "Kraftstoffbalken-Farbe bei niedrigem Stand (Hex - leer = Standard)",
    "editor.low_threshold": "Schwellenwert für niedrigen Stand (%)",
    "editor.show_image": "Fahrzeugbild anzeigen",
    "editor.image_crop_top": "Bild oben zuschneiden",
    "editor.image_crop_bottom": "Bild unten zuschneiden",
    "editor.image_zoom": "Bildzoom",
    "editor.show_map": "Mini-Karte anzeigen",
    "editor.map_height": "Höhe der Mini-Karte",
    "editor.map_hours_to_show": "Mini-Karte: Stunden Standortverlauf (0 = nur aktuelle Position)",
    "editor.show_buttons": "Schnellinfo-Kacheln anzeigen",
    "editor.quick_tiles": "Schnellinfo-Kacheln (Reihenfolge = Anzeigereihenfolge)",
    "editor.leasing_entity": "Leasing-Sensor (optional)",
    "editor.leasing_tiles": "Leasing-Kacheln (Reihenfolge = Anzeige)",
    "editor.additional_cards": "Zusätzliche Entitätskacheln",
    "editor.language": "Kartensprache",
    "editor.lang_auto": "Automatisch (HA-Sprache)",
  },
  nb: {
    location: "Posisjon",
    location_unavailable: "Posisjon utilgjengelig",
    away: "Borte",
    home: "Hjemme",
    range: "Rekkevidde",
    fuel: "Drivstoff",
    motion: "Bevegelse",
    moving: "I bevegelse",
    parked: "Parkert",
    charging: "Lading",
    level: "Nivå",
    tires: "Dekk",
    tire: "Dekk",
    mileage: "Kilometerstand",
    lease_remaining: "Leasing gjenstår",
    monthly_budget: "Gjenstår/måned",
    monthly_average: "Snitt/måned",
    km_balance: "km-balanse",
    driven: "Kjørt",
    target_today: "Mål i dag",
    total_distance: "Total kjørelengde",
    lease_start: "Leasingstart",
    lease_end: "Leasingslutt",
    projected_at_end: "Anslag ved slutt",
    cost_refund: "Kostnad / refusjon",
    excess_km: "Overkjørte km",
    shortfall_km: "Underkjørte km",
    payment_due: "Tilleggsbetaling",
    refund: "Refusjon",
    unit_days_short: "d",
    unit_months_short: "mnd",
    doors_overall: "Dører samlet",
    lock: "Lås",
    locked: "Låst",
    unlocked: "Ulåst",
    alarm: "Alarm",
    alarm_triggered: "Alarm: UTLØST",
    alarm_unavailable: "Alarmstatus utilgjengelig",
    windows: "Vinduer",
    windows_closed: "lukket",
    windows_open_count: "åpne",
    charging_active: "aktiv",
    lights: "Lys",
    lights_on: "på",
    lights_off: "av",
    hood_tailgate_open: "Panser og bakluke åpne",
    hood_open: "Panser åpent",
    tailgate_open: "Bakluke åpen",
    hood_tailgate_closed: "Panser og bakluke: lukket",
    total_range: "Total rekkevidde",
    ev: "EV",
    unknown: "ukjent",
    select_vehicle: "Velg et kjøretøy i kortredigeringen.",
    vehicle_not_found: "Kjøretøyet er ikke funnet ennå. Prøv igjen om noen sekunder.",
    no_tracker: "Ingen sporingsentitet for kjøretøyet tilgjengelig",
    tracker_unavailable: "Sporingsentiteten er utilgjengelig",
    map_loading: "Laster kart…",
    map_failed: "Kunne ikke laste Home Assistant-kartet",
    "state.chargingactive": "Lader",
    "state.chargingended": "Lading fullført",
    "state.nocharging": "Lader ikke",
    "state.chargingpaused": "Lading pauset",
    "state.chargingerror": "Ladefeil",
    "state.doorstiltcabin": "Dører på gløtt",
    "state.doorsonly": "Kun dører",
    "state.secured": "Sikret",
    "state.open": "Åpen",
    "state.closed": "Lukket",
    "state.locked": "Låst",
    "state.unlocked": "Ulåst",
    "editor.device_id": "Kjøretøy",
    "editor.license_plate": "Registreringsnummer (vises i stedet for VIN)",
    "editor.show_title": "Vis kjøretøynavn / kortoverskrift",
    "editor.soc_source": "Kilde for batterinivå",
    "editor.soc_soc": "BMW ladenivå (sist kjent)",
    "editor.soc_predicted": "Predikert ladenivå (under lading)",
    "editor.soc_magic": "Magisk SOC (under kjøring)",
    "editor.show_indicators": "Vis indikatorrad",
    "editor.color_badge_alert": "Merkefarge åpen/ulåst (hex, f.eks. #f44336 - tom for standard)",
    "editor.color_badge_good": "Merkefarge låst/lukket (hex, f.eks. #4caf50 - tom for standard)",
    "editor.show_range": "Vis ladenivå- og rekkeviddesøyle",
    "editor.fuel_level_display": "Verdi på drivstoffnivå-knapp",
    "editor.fuel_level_percentage": "Prosent (%)",
    "editor.fuel_level_litres": "Liter (L)",
    "editor.color_ev": "Farge på batterisøyle (hex, f.eks. #4caf50 - tom for standard)",
    "editor.color_ev_low": "Farge på batterisøyle ved lavt nivå (hex - tom for standard)",
    "editor.color_fuel": "Farge på drivstoffsøyle (hex, f.eks. #ff9800 - tom for standard)",
    "editor.color_fuel_low": "Farge på drivstoffsøyle ved lavt nivå (hex - tom for standard)",
    "editor.low_threshold": "Terskel for lavt nivå (%)",
    "editor.show_image": "Vis bilde av kjøretøyet",
    "editor.image_crop_top": "Beskjær bilde øverst",
    "editor.image_crop_bottom": "Beskjær bilde nederst",
    "editor.image_zoom": "Bildezoom",
    "editor.show_map": "Vis minikart",
    "editor.map_height": "Høyde på minikart",
    "editor.map_hours_to_show": "Minikart: timer med posisjonshistorikk (0 = kun nåværende posisjon)",
    "editor.show_buttons": "Vis hurtiginfo-knapper",
    "editor.quick_tiles": "Hurtiginfo-felt (rekkefølge = visningsrekkefølge)",
    "editor.leasing_entity": "Leasingsensor (valgfri)",
    "editor.leasing_tiles": "Leasingfelt (rekkefølge = visningsrekkefølge)",
    "editor.additional_cards": "Ekstra entitetsruter",
    "editor.language": "Kortspråk",
    "editor.lang_auto": "Auto (Home Assistant-språk)",
  },
};

const QUICK_TILE_OPTIONS = [
  { value: "location", labelKey: "location" },
  { value: "range", labelKey: "range" },
  { value: "motion", labelKey: "motion" },
  { value: "charging", labelKey: "charging" },
  { value: "tires", labelKey: "tires" },
  { value: "mileage", labelKey: "mileage" },
];
const DEFAULT_QUICK_TILES = ["location", "range", "motion", "charging", "tires", "mileage"];

// value = tile key in the render registry, label = translation key for the editor
const LEASE_TILE_OPTIONS = [
  { value: "lease_remaining", labelKey: "lease_remaining" },
  { value: "monthly_budget", labelKey: "monthly_budget" },
  { value: "monthly_average", labelKey: "monthly_average" },
  { value: "km_balance", labelKey: "km_balance" },
  { value: "driven", labelKey: "driven" },
  { value: "target", labelKey: "target_today" },
  { value: "total", labelKey: "total_distance" },
  { value: "lease_start", labelKey: "lease_start" },
  { value: "lease_end", labelKey: "lease_end" },
  { value: "projected", labelKey: "projected_at_end" },
  { value: "cost", labelKey: "cost_refund" },
];
const DEFAULT_LEASE_TILES = ["lease_remaining", "monthly_budget", "projected", "cost"];

// A key taken from the card's configuration is looked up among an object's
// own entries only: "constructor" or "toString" would otherwise be found on
// every object and pass for a language or a tile.
const hasOwn = (object, key) => Object.prototype.hasOwnProperty.call(object, key);

const resolveLang = (cfg, hass) => {
  const configured = typeof cfg?.language === "string" && cfg.language !== "auto" ? cfg.language : "";
  const raw = (configured || hass?.locale?.language || hass?.language || DEFAULT_LANG).toLowerCase();
  const short = raw.split("-")[0] === "no" ? "nb" : raw.split("-")[0];
  return hasOwn(TRANSLATIONS, raw) ? raw : hasOwn(TRANSLATIONS, short) ? short : DEFAULT_LANG;
};

const localize = (lang, key) =>
  TRANSLATIONS[lang]?.[key] ?? TRANSLATIONS[DEFAULT_LANG]?.[key] ?? key;

const humanizeLocationState = (rawState, t) => {
  if (rawState === undefined || rawState === null) return t("location_unavailable");
  const normalized = String(rawState).trim().toLowerCase();
  if (!normalized || normalized === "unknown" || normalized === "unavailable") return t("location_unavailable");
  if (normalized === "not_home") return t("away");
  if (normalized === "home") return t("home");
  return String(rawState).replaceAll("_", " ");
};

const humanizeStateValue = (rawState, t) => {
  if (rawState === undefined || rawState === null) return "—";
  const normalized = String(rawState).trim().toLowerCase();
  if (!normalized || normalized === "unknown" || normalized === "unavailable") return "—";
  const key = `state.${normalized}`;
  const translated = t(key);
  if (translated !== key) return translated;

  return normalized
    .replaceAll("_", " ")
    .split(" ")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
};

const attrNumber = (stateObj, key) => {
  const value = Number(stateObj?.attributes?.[key]);
  return Number.isFinite(value) ? value : NaN;
};

const formatSignedDistance = (value, unit) => {
  if (!Number.isFinite(value)) return "—";
  const rounded = Math.round(value);
  return `${rounded > 0 ? "+" : ""}${rounded.toLocaleString()} ${unit || "km"}`;
};

const formatAbsDistance = (value, unit) => {
  if (!Number.isFinite(value)) return "—";
  return `${Math.abs(Math.round(value)).toLocaleString()} ${unit || "km"}`;
};

const formatLeaseDate = (value, lang) => {
  if (!value) return "—";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toLocaleDateString(lang);
};

// positive = extra distance / extra cost (alert), negative = under distance / refund (good)
const leaseDeltaClass = (value) =>
  !Number.isFinite(value) || Math.round(value) === 0 ? "" : value > 0 ? "alert" : "good";

const formatLeaseRemaining = (days, months, t) => {
  if (Number.isFinite(days) && days < 61) return `${Math.max(0, Math.round(days))} ${t("unit_days_short")}`;
  if (Number.isFinite(months)) return `${months} ${t("unit_months_short")}`;
  return "—";
};

const formatLeaseCost = (value, currency) => {
  if (!Number.isFinite(value)) return "—";
  try {
    return new Intl.NumberFormat(undefined, { style: "currency", currency: currency || "EUR" }).format(value);
  } catch {
    return `${value.toFixed(2)} ${currency || "EUR"}`;
  }
};

class BmwCardataVehicleCard extends HTMLElement {
  setConfig(config) {
    const cfg = config || {};
    this._config = cfg.license_plate
      ? { ...cfg, license_plate: sanitizePlate(cfg.license_plate) }
      : cfg;
    this._initialized = false;
    this._vehicles = null;
    this._vehiclesFetchedAt = 0;
    this._fetchInFlight = null;
  }

  getCardSize() {
    const cfg = this._config || {};
    let size = 5;
    if (boolConfig(cfg, "show_image", true)) size += 2;
    if (boolConfig(cfg, "show_map", true)) size += mapHeightConfig(cfg) / CARD_SIZE_UNIT_PX;
    if (boolConfig(cfg, "show_buttons", true)) size += 2;
    if (cfg.leasing_entity) {
      const tileCount = Array.isArray(cfg.leasing_tiles) && cfg.leasing_tiles.length
        ? cfg.leasing_tiles.length
        : DEFAULT_LEASE_TILES.length;
      size += Math.ceil(tileCount / 2) / 2;
    }
    const additionalCount = configuredAdditionalCards(cfg).length;
    if (additionalCount) {
      // Built-in quick tiles usually occupy five slots; additional tiles fill
      // the last free slot before introducing another grid row.
      const showButtons = boolConfig(cfg, "show_buttons", true);
      const baseRows = showButtons ? Math.ceil(5 / 2) : 0;
      const totalRows = Math.ceil(((showButtons ? 5 : 0) + additionalCount) / 2);
      size += Math.max(0, totalRows - baseRows) * 1.3;
    }
    return size;
  }

  static getConfigForm() {
    // Static context has no hass reference; read the UI language from the
    // home-assistant root element (common custom-card pattern), fall back to en.
    const lang = resolveLang({}, document.querySelector("home-assistant")?.hass);
    const t = (key) => localize(lang, key);
    return {
      schema: [
        {
          name: "device_id",
          required: true,
          selector: {
            device: { integration: "cardata" },
          },
        },
        { name: "license_plate", selector: { text: {} } },
        { name: "show_title", selector: { boolean: {} } },
        {
          name: "soc_source",
          selector: {
            select: {
              options: [
                { value: "soc", label: t("editor.soc_soc") },
                { value: "predicted", label: t("editor.soc_predicted") },
                { value: "magic", label: t("editor.soc_magic") },
              ],
              mode: "dropdown",
            },
          },
        },
        { name: "show_indicators", selector: { boolean: {} } },
        { name: "color_badge_alert", selector: { text: {} } },
        { name: "color_badge_good", selector: { text: {} } },
        { name: "show_range", selector: { boolean: {} } },
        { name: "color_ev", selector: { text: {} } },
        { name: "color_ev_low", selector: { text: {} } },
        { name: "color_fuel", selector: { text: {} } },
        { name: "color_fuel_low", selector: { text: {} } },
        {
          name: "low_threshold",
          selector: {
            number: {
              mode: "box",
              min: 0,
              max: 100,
              step: 1,
              unit_of_measurement: "%",
            },
          },
        },
        { name: "show_image", selector: { boolean: {} } },
        {
          name: "image_crop_top",
          selector: {
            number: {
              mode: "box",
              min: 0,
              max: 40,
              step: 1,
              unit_of_measurement: "%",
                    },
          },
        },
        {
          name: "image_crop_bottom",
          selector: {
            number: {
              mode: "box",
              min: 0,
              max: 40,
              step: 1,
              unit_of_measurement: "%",
            },
          },
        },
        {
          name: "image_zoom",
          selector: {
            number: {
              mode: "box",
              min: 50,
              max: 200,
              step: 5,
              unit_of_measurement: "%",
            },
          },
        },		
        { name: "show_map", selector: { boolean: {} } },
        {
          name: "map_height",
          selector: {
            number: {
              mode: "box",
              unit_of_measurement: "px",
            },
          },
        },
        {
          name: "map_hours_to_show",
          selector: {
            number: {
              mode: "box",
              min: 0,
              unit_of_measurement: "h",
            },
          },
        },
        { name: "show_buttons", selector: { boolean: {} } },
        {
          name: "quick_tiles",
          selector: {
            select: {
              multiple: true,
              mode: "dropdown",
              options: QUICK_TILE_OPTIONS.map((opt) => ({ value: opt.value, label: t(opt.labelKey) })),
            },
          },
        },
        {
          name: "fuel_level_display",
          selector: {
            select: {
              options: [
                { value: "percentage", label: t("editor.fuel_level_percentage") },
                { value: "litres", label: t("editor.fuel_level_litres") },
              ],
              mode: "dropdown",
            },
          },
        },
        {
          name: "leasing_entity",
          selector: { entity: { domain: "sensor" } },
        },
        {
          name: "leasing_tiles",
          selector: {
            select: {
              multiple: true,
              mode: "dropdown",
              options: LEASE_TILE_OPTIONS.map((opt) => ({ value: opt.value, label: t(opt.labelKey) })),
            },
          },
        },
        {
          name: "additional_cards",
          selector: {
            object: {
              multiple: true,
              label_field: "entity",
              fields: {
                entity: { label: "Entity", required: true, selector: { entity: {} } },
                name: { label: "Name", selector: { text: {} } },
                icon: { label: "Icon", selector: { icon: {} } },
              },
            },
          },
        },
        {
          name: "language",
          selector: {
            select: {
              options: [
                { value: "auto", label: t("editor.lang_auto") },
                { value: "en", label: "English" },
                { value: "de", label: "Deutsch" },
                { value: "nb", label: "Norsk" },
                { value: "sv", label: "Svenska" },
              ],
              mode: "dropdown",
            },
          },
        },
      ],
      computeLabel: (schema) => {
        const key = `editor.${schema.name}`;
        const label = t(key);
        return label === key ? undefined : label;
      },
    };
  }

  static getStubConfig() {
    return {
      soc_source: "soc",
      show_title: true,
      show_indicators: true,
      show_range: true,
      show_image: true,
      show_map: true,
      map_height: MAP_HEIGHT_DEFAULT,
      show_buttons: true,
      fuel_level_display: "percentage",
    };
  }

  set hass(hass) {
    this._hass = hass;
    if (!this._config) return;

    if (!this._initialized) {
      this._initialized = true;
      // setConfig on a live card comes back here, and a shadow root can only
      // be attached once. The rebuild below also drops the mounted map card.
      if (!this.shadowRoot) this.attachShadow({ mode: "open" });
      this._dropMapCard();
      this.shadowRoot.innerHTML = `
        <style>
          :host { display: block; }

          /* Sizes and radii mirror the native tile card and its features:
           * 56px tile rows, 42px feature controls, 36px icon circles, 20% tint. */
          .vin {
            color: var(--secondary-text-color);
            font-size: var(--ha-font-size-s, 12px);
            font-weight: var(--ha-font-weight-normal, 400);
            line-height: var(--ha-line-height-condensed, 1.2);
            letter-spacing: 0.4px;
          }
          .vin:empty { display: none; }
          #main-wrapper {
            display: grid;
            gap: var(--ha-space-3, 12px);
          }
          .vin:not(:empty) + #main-wrapper {
            margin-top: var(--ha-space-3, 12px);
          }
          #main-wrapper > :empty { display: none; }

          .indicators {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(60px, 1fr));
            gap: var(--ha-space-3, 12px);
          }
          .indicator {
            --tile-color: var(--state-inactive-color);
            --ha-ripple-color: var(--tile-color);
            --mdc-icon-size: 20px;
            appearance: none;
            position: relative;
            overflow: hidden;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            height: 42px;
            margin: 0;
            padding: 0;
            border: 0;
            border-radius: var(--ha-border-radius-lg, 12px);
            background: none;
            color: var(--tile-color);
            -webkit-tap-highlight-color: transparent;
            transition: color 180ms ease-in-out;
          }
          .indicator::before {
            content: "";
            position: absolute;
            inset: 0;
            background-color: var(--tile-color);
            opacity: 0.2;
            transition: background-color 180ms ease-in-out, opacity 180ms ease-in-out;
            pointer-events: none;
          }
          .indicator ha-icon {
            position: relative;
          }
          .indicator:focus { outline: none; }
          .indicator:focus-visible { box-shadow: 0 0 0 2px var(--tile-color); }
          .indicator.ok { --tile-color: var(--state-icon-color); }
          .indicator.alert { --tile-color: var(--error-color); }
          .indicator.good { --tile-color: var(--state-icon-color); }
          .indicator.charging {
            animation: chargingBadgePulse 1.4s ease-in-out infinite;
          }

          .range-box {
            display: grid;
            gap: var(--ha-space-2, 8px);
          }
          .range-top {
            display: flex;
            align-items: center;
            gap: var(--ha-space-3, 12px);
          }
          .bar-wrap,
          .bar-wrap-unified {
            --tile-color: var(--state-icon-color);
            position: relative;
            flex: 1 1 auto;
            height: 42px;
            border-radius: var(--ha-border-radius-lg, 12px);
            overflow: hidden;
            cursor: pointer;
          }
          .bar-wrap-unified {
            display: flex;
          }
          .bar-wrap::before,
          .bar-wrap-unified::before {
            content: "";
            position: absolute;
            inset: 0;
            background-color: var(--tile-color);
            opacity: 0.2;
          }
          .bar-level {
            position: relative;
            height: 100%;
            background: var(--tile-color);
            transition: width 180ms ease-in-out;
            overflow: hidden;
          }
          .bar-wrap.charging .bar-level {
            animation: chargingBarPulse 1.8s ease-in-out infinite;
          }
          .bar-wrap.charging .bar-level::after,
          .bar-wrap-unified.charging .bar-segment-unified.ev::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(
              110deg,
              transparent 10%,
              rgba(255, 255, 255, 0.35) 45%,
              transparent 80%
            );
            transform: translateX(-120%);
            animation: chargingSweep 2.3s linear infinite;
            pointer-events: none;
          }
          .energy-text {
            position: absolute;
            left: var(--ha-space-3, 12px);
            top: 50%;
            transform: translateY(-50%);
            color: var(--text-primary-color, #fff);
            font-size: var(--ha-font-size-m, 14px);
            font-weight: var(--ha-font-weight-medium, 500);
            text-shadow: 0 1px 2px rgb(0 0 0 / 35%);
          }
          .range-value {
            display: flex;
            align-items: center;
            gap: var(--ha-space-2, 8px);
            color: var(--primary-text-color);
            font-size: var(--ha-font-size-m, 14px);
            font-weight: var(--ha-font-weight-medium, 500);
            white-space: nowrap;
            cursor: pointer;
          }

          /* PHEV unified bar */
          .bar-wrap-unified.charging {
            animation: chargingBarPulse 1.8s ease-in-out infinite;
          }
          .bar-segment-unified {
            position: relative;
            height: 100%;
            overflow: hidden;
            transition: width 180ms ease-in-out;
          }
          .bar-segment-unified.ev {
            background: var(--success-color, #4caf50);
          }
          .bar-segment-unified.fuel {
            background: var(--warning-color, #ff9800);
          }
          .range-split-labels {
            display: flex;
            justify-content: space-between;
            gap: var(--ha-space-3, 12px);
          }
          .range-split-label {
            --mdc-icon-size: 18px;
            display: flex;
            align-items: center;
            gap: var(--ha-space-2, 8px);
            flex: 1;
            cursor: pointer;
            font-size: var(--ha-font-size-s, 12px);
          }
          .range-split-label.ev {
            color: var(--success-color, #4caf50);
          }
          .range-split-label.fuel {
            color: var(--warning-color, #ff9800);
          }

          .image {
            width: 100%;
            border-radius: var(--ha-border-radius-lg, 12px);
            overflow: hidden;
            cursor: pointer;
          }
          .image img {
            width: 100%;
            display: block;
            object-fit: cover;
            object-position: center;
            transform-origin: center center;
            transform: scale(var(--image-zoom, 1));
            margin-top: calc(-1 * var(--image-crop-top, 0%));
            margin-bottom: calc(-1 * var(--image-crop-bottom, 0%));
          }
          .image.charging img {
            animation: chargingImagePulse 2.2s ease-in-out infinite;
          }

          .map {
            border-radius: var(--ha-border-radius-lg, 12px);
            overflow: hidden;
            background: var(--secondary-background-color);
          }
          .map hui-map-card {
            --ha-card-border-width: 0;
            display: block;
            width: 100%;
            height: var(--map-height, ${MAP_HEIGHT_DEFAULT}px);
          }
          .map-mount {
            height: var(--map-height, ${MAP_HEIGHT_DEFAULT}px);
            overflow: hidden;
          }
          .map-mount > * {
            height: 100%;
          }
          .map-fallback {
            height: var(--map-height, ${MAP_HEIGHT_DEFAULT}px);
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--secondary-text-color);
            font-size: var(--ha-font-size-s, 12px);
          }

          .tile-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: var(--ha-space-2, 8px);
          }
          .tile-item {
            --tile-color: var(--state-icon-color);
            --ha-ripple-color: var(--tile-color);
            --ha-ripple-hover-opacity: 0.04;
            --ha-ripple-pressed-opacity: 0.12;
            -webkit-tap-highlight-color: transparent;
            transition: box-shadow 180ms ease-in-out, border-color 180ms ease-in-out;
          }
          .tile-item.alert { --tile-color: var(--error-color); }
          .tile-item.good { --tile-color: var(--success-color); }
          .tile-item:has(.tile-item-bg:focus-visible) {
            border-color: var(--tile-color);
            box-shadow: var(--ha-card-box-shadow, 0 0 0 0 transparent), 0 0 0 1px var(--tile-color);
          }
          /* Both layers extend under the card border, like the native tile container. */
          .tile-item-bg {
            position: absolute;
            inset: 0;
            margin: calc(-1 * var(--ha-card-border-width, 1px));
            border-radius: inherit;
            overflow: hidden;
            cursor: pointer;
          }
          .tile-item-bg:focus { outline: none; }
          .tile-item-content {
            position: relative;
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0 10px;
            margin: calc(-1 * var(--ha-card-border-width, 1px));
            min-height: 56px;
            min-width: 0;
            box-sizing: border-box;
            pointer-events: none;
          }
          .tile-item-content ha-tile-icon {
            --tile-icon-color: var(--tile-color);
            position: relative;
            padding: 6px;
            margin: -6px;
            flex: none;
            pointer-events: auto;
          }
          .tile-item-content ha-tile-info {
            min-width: 0;
          }

          @media (max-width: 520px) {
            .tile-grid {
              grid-template-columns: 1fr;
            }
            .indicators {
              grid-template-columns: repeat(3, minmax(0, 1fr));
            }
          }

          @keyframes chargingBadgePulse {
            0% { filter: brightness(1); }
            50% { filter: brightness(1.45); }
            100% { filter: brightness(1); }
          }

          @keyframes chargingBarPulse {
            0% { filter: brightness(1); }
            50% { filter: brightness(1.18); }
            100% { filter: brightness(1); }
          }

          @keyframes chargingSweep {
            0% { transform: translateX(-120%); }
            100% { transform: translateX(120%); }
          }

          @keyframes chargingImagePulse {
            0% { filter: brightness(1) saturate(1); }
            50% { filter: brightness(1.08) saturate(1.1); }
            100% { filter: brightness(1) saturate(1); }
          }
        </style>
        <ha-card>
          <h1 class="card-header" id="name"></h1>
          <div class="card-content">
            <div class="vin" id="vin"></div>
            <main id="main-wrapper">
              <div id="indicators"></div>
              <div id="images"></div>
              <div id="range_info"></div>
              <div id="mini_map"></div>
              <div id="buttons"></div>
              <div id="leasing"></div>
              <div id="additional_cards"></div>
            </main>
          </div>
        </ha-card>
      `;
      this._nameEl = this.shadowRoot.getElementById("name");
      this._bindInteractions();
    }

    this._maybeFetchVehicles();
    this._render();
  }

  _maybeFetchVehicles() {
    const hass = this._hass;
    if (!hass || typeof hass.callWS !== "function") return;

    const now = Date.now();
    if (this._vehicles && now - this._vehiclesFetchedAt < CACHE_MS) return;
    if (this._fetchInFlight) return;

    this._fetchInFlight = hass
      .callWS({ type: WS_TYPE })
      .then((payload) => {
        this._vehicles = Array.isArray(payload?.vehicles) ? payload.vehicles : [];
        this._vehiclesFetchedAt = Date.now();
      })
      .catch(() => {
        // Keep placeholders; card remains functional.
      })
      .finally(() => {
        this._fetchInFlight = null;
        this._render();
      });
  }

  _bindInteractions() {
    if (!this.shadowRoot || this._interactionsBound) return;
    this._interactionsBound = true;
    const entityIdFrom = (node) => {
      if (!(node instanceof Element)) return "";
      const target = node.closest("[data-entity-id]");
      return target ? target.getAttribute("data-entity-id") || "" : "";
    };
    const insideTileIcon = (node) => node instanceof Element && Boolean(node.closest("ha-tile-icon"));
    // ha-tile-icon runs Home Assistant's action handler, which cancels the
    // synthesized click on touch devices, so its taps arrive as "action" events.
    this.shadowRoot.addEventListener("click", (event) => {
      if (insideTileIcon(event.target)) return;
      this._openMoreInfo(entityIdFrom(event.target));
    });
    this.shadowRoot.addEventListener("action", (event) => {
      if (event.detail?.action !== "tap" || !insideTileIcon(event.target)) return;
      this._openMoreInfo(entityIdFrom(event.target));
    });
    this.shadowRoot.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const node = event.target;
      if (!(node instanceof Element) || node.getAttribute("role") !== "button") return;
      const entityId = entityIdFrom(node);
      if (!entityId) return;
      event.preventDefault();
      this._openMoreInfo(entityId);
    });
  }

  // The header must leave the DOM when hidden: ha-card spaces .card-content
  // by sibling position, so a hidden header would still pull the content up.
  _setTitleVisible(visible) {
    const nameEl = this._nameEl;
    if (!nameEl) return;
    if (visible) {
      if (!nameEl.isConnected) this.shadowRoot.querySelector("ha-card").prepend(nameEl);
    } else if (nameEl.isConnected) {
      nameEl.remove();
    }
  }

  _openMoreInfo(entityId) {
    if (!entityId) return;
    this.dispatchEvent(
      new CustomEvent("hass-more-info", {
        bubbles: true,
        composed: true,
        detail: { entityId },
      })
    );
  }

  async _createMapCard(hass, trackerEntityId, hoursToShow) {
    try {
      if (!window.loadCardHelpers) return null;
      const helpers = await window.loadCardHelpers();
      if (!helpers?.createCardElement) return null;
      // Picture first (default label_mode), fall back to icon mode only when
      // there's no entity_picture to show - otherwise label_mode:"icon" would
      // suppress a picture that's actually there.
      const hasPicture = !!hass?.states?.[trackerEntityId]?.attributes?.entity_picture;
      const mapCard = helpers.createCardElement({
        type: "map",
        entities: hasPicture ? [trackerEntityId] : [{ entity: trackerEntityId, label_mode: "icon" }],
        default_zoom: 14,
        hours_to_show: hoursToShow,
      });
      mapCard.layout = "grid";
      mapCard.hass = hass;
      return mapCard;
    } catch {
      return null;
    }
  }

  // Forget the mounted map card, and any still loading, once its DOM is gone
  _dropMapCard() {
    this._cachedMapCard = null;
    this._cachedMapTracker = null;
    this._mapRenderToken = (this._mapRenderToken || 0) + 1;
  }

  _renderMap(target, hass, trackerEntityId, hoursToShow, t) {
    if (!target) return;
    // This method writes the DOM directly, so the _setHtml cache is stale.
    target._lastHtml = undefined;

    if (!trackerEntityId) {
      this._cachedMapCard = null;
      this._cachedMapTracker = null;
      target.innerHTML = `
        <div class="map">
          <div class="map-fallback">${escapeHtml(t("no_tracker"))}</div>
        </div>
      `;
      return;
    }

    if (!hass?.states?.[trackerEntityId]) {
      this._cachedMapCard = null;
      this._cachedMapTracker = null;
      target.innerHTML = `
        <div class="map">
          <div class="map-fallback">${escapeHtml(t("tracker_unavailable"))}: ${escapeHtml(trackerEntityId)}</div>
        </div>
      `;
      return;
    }

    // Reuse existing map card — just update hass.
    if (this._cachedMapCard && this._cachedMapTracker === trackerEntityId) {
      this._cachedMapCard.hass = hass;
      return;
    }

    this._cachedMapCard = null;
    this._cachedMapTracker = null;

    const renderToken = (this._mapRenderToken || 0) + 1;
    this._mapRenderToken = renderToken;

    const wrapper = document.createElement("div");
    wrapper.className = "map";

    const mapMount = document.createElement("div");
    mapMount.className = "map-mount";
    mapMount.innerHTML = `<div class="map-fallback">${escapeHtml(t("map_loading"))}</div>`;

    wrapper.appendChild(mapMount);
    target.replaceChildren(wrapper);

    this._createMapCard(hass, trackerEntityId, hoursToShow).then((mapCard) => {
      if (!target.isConnected) return;
      if (this._mapRenderToken !== renderToken) return;
      if (!mapCard) {
        mapMount.innerHTML = `<div class="map-fallback">${escapeHtml(t("map_failed"))}</div>`;
        return;
      }
      this._cachedMapCard = mapCard;
      this._cachedMapTracker = trackerEntityId;
      mapMount.replaceChildren(mapCard);
    });
  }

  // Compare against the string written last time, not against the live DOM.
  // The browser serializes attributes differently from the template (for
  // example `interactive` comes back as `interactive=""`), and a false
  // mismatch would rebuild the section on every state update, which drops
  // hover state and swallows clicks in progress.
  _setHtml(el, html) {
    if (!el || el._lastHtml === html) return;
    el._lastHtml = html;
    el.innerHTML = html;
  }

  _render() {
    if (!this.shadowRoot) return;

    const hass = this._hass;
    const cfg = this._config || {};
    const deviceId = cfg.device_id;
    const lang = resolveLang(cfg, hass);
    const t = (key) => localize(lang, key);

    if (!deviceId) {
      this._renderMessage(t("select_vehicle"));
      return;
    }

    const vehicles = this._vehicles || [];
    const vehicle = vehicles.find((v) => v && v.device_id === deviceId);
    if (!vehicle) {
      this._renderMessage(t("vehicle_not_found"));
      return;
    }

    const nameEl = this._nameEl;
    const vinEl = this.shadowRoot.getElementById("vin");
    const indicatorsEl = this.shadowRoot.getElementById("indicators");
    const rangeEl = this.shadowRoot.getElementById("range_info");
    const imageEl = this.shadowRoot.getElementById("images");
    const mapEl = this.shadowRoot.getElementById("mini_map");
    const buttonsEl = this.shadowRoot.getElementById("buttons");

    const vin = vehicle.vin || "";
    const name = vehicle.name || vin || "BMW CarData";
    const entities = vehicle.entities || {};

    const read = (key) => hass?.states?.[entities[key]];

    const showTitle = boolConfig(cfg, "show_title", true);
    this._setTitleVisible(showTitle);
    nameEl.textContent = showTitle ? name : "";
    vinEl.textContent = cfg.license_plate || vin;

    const showIndicators = boolConfig(cfg, "show_indicators", true);
    const showRange = boolConfig(cfg, "show_range", true);
    const showImage = boolConfig(cfg, "show_image", true);
    const showMap = boolConfig(cfg, "show_map", true);
    const showButtons = boolConfig(cfg, "show_buttons", true);
    const additionalItems = additionalCardItems(cfg, hass);
    const mapEntityId = entities.device_tracker;

    const imageCropTop = Number.isFinite(Number(cfg.image_crop_top))
      ? Number(cfg.image_crop_top)
      : 0;

    const imageCropBottom = Number.isFinite(Number(cfg.image_crop_bottom))
      ? Number(cfg.image_crop_bottom)
      : 0;

    const imageZoom = Number.isFinite(Number(cfg.image_zoom))
      ? Number(cfg.image_zoom)
      : 100;

    imageEl.style.setProperty("--image-crop-top", `${imageCropTop}%`);
    imageEl.style.setProperty("--image-crop-bottom", `${imageCropBottom}%`);
    imageEl.style.setProperty("--image-zoom", imageZoom / 100);

    mapEl.style.setProperty("--map-height", `${mapHeightConfig(cfg)}px`);

    const lockState = normalizeState(read("doors_lock"));
    const doorsOverallStateObj = read("doors_overall");
    const doorsOverallState = compactStateLabel(doorsOverallStateObj, t);
    const doorsOverallRaw = normalizeState(doorsOverallStateObj);
    const alarmActiveStateObj = read("alarm_active");
    const alarmArmingStateObj = read("alarm_arming");
    const alarmActiveState = normalizeState(alarmActiveStateObj);
    const alarmArmingLabel = compactStateLabel(alarmArmingStateObj, t);
    const chargingState = normalizeState(read("charging_state"));
    const lockEntity = entities.doors_lock || "";
    const doorsOverallEntity = entities.doors_overall || "";
    const motionEntity = entities.motion_state || "";
    const motionStateObj = read("motion_state");
    const alarmActiveEntity = entities.alarm_active || "";
    const alarmArmingEntity = entities.alarm_arming || "";
    const chargingEntity = entities.charging_state || "";
    const windowEntity =
      entities.window_front_driver ||
      entities.window_front_passenger ||
      entities.window_rear_driver ||
      entities.window_rear_passenger ||
      "";
    const lightsEntity = entities.lights || "";
    const hoodEntity = entities.hood || "";
    const tailgateEntity = entities.tailgate || "";
    const socSourceKey = cfg.soc_source === "predicted" ? "soc_predicted" : cfg.soc_source === "magic" ? "soc_magic" : "soc";
    const socEntity = entities[socSourceKey] || entities.soc || "";
    const socState = socEntity ? hass?.states?.[socEntity] : undefined;
    const fuelLevelEntity = entities.fuel_level || "";
    const rangeEntity = entities.range_total || "";
    const remainingFuelEntity = entities.remaining_fuel || "";
    const rangeElectricEntity = entities.range_electric || "";
    const rangeFuelEntity = entities.range_fuel || "";

    const windows = windowSummary([
      read("window_front_driver"),
      read("window_front_passenger"),
      read("window_rear_driver"),
      read("window_rear_passenger"),
    ]);
    const openWindows = windows.open;

    const hoodOpen = isOpenState(read("hood"));
    const tailgateOpen = isOpenState(read("tailgate"));
    const lightsOn = isOnState(read("lights"));
    const hasAlarm =
      Boolean(alarmActiveEntity && hasUsableState(alarmActiveStateObj)) ||
      Boolean(alarmArmingEntity && hasUsableState(alarmArmingStateObj));
    const alarmIsActive = alarmActiveState === "on" || alarmActiveState === "true";
    const alarmArmingState = normalizeState(alarmArmingStateObj);
    const alarmIsArmed = alarmArmingState !== "" && alarmArmingState !== "unarmed";
    const motionState = normalizeState(motionStateObj);
    const motionKnown = motionState !== "";
    const isMoving = motionState === "on" || motionState === "true" || motionState.includes("moving");
    const hasCharging = Boolean(chargingEntity && hasUsableState(read("charging_state")));
    const hasFuelLevel = Boolean(fuelLevelEntity && hasUsableState(read("fuel_level")));
    const hasSoc = Boolean(socEntity && hasUsableState(socState));
    const hasFuelRemaining = Boolean(remainingFuelEntity && hasUsableState(read("remaining_fuel")));
    const hasRange = Boolean(rangeEntity && hasUsableState(read("range_total")));
    const hasRangeElectric = Boolean(rangeElectricEntity && hasUsableState(read("range_electric")));
    const hasRangeFuel = Boolean(rangeFuelEntity && hasUsableState(read("range_fuel")));
    const isPHEV = hasRangeElectric && hasRangeFuel;
    const tankCapValue = toNumberOrZero(read("manual_tank_capacity"));
    const fuelLitres = toNumberOrZero(read("remaining_fuel"));
    const hasFuelWithCap = hasFuelRemaining && tankCapValue > 0;
    const primaryLevelState = hasSoc ? socState : hasFuelLevel ? read("fuel_level") : (hasFuelWithCap || hasFuelRemaining) ? read("remaining_fuel") : null;
    const primaryLevelEntity = hasSoc ? socEntity : hasFuelLevel ? fuelLevelEntity : hasFuelRemaining ? remainingFuelEntity : "";
    const primaryLevelValue = hasSoc ? clamp(Math.round(toNumberOrZero(socState)), 0, 100) : hasFuelLevel ? clamp(Math.round(toNumberOrZero(read("fuel_level"))), 0, 100) : hasFuelWithCap ? clamp(Math.round(fuelLitres / tankCapValue * 100), 0, 100) : 0;
    const primaryLevelLabel = hasSoc ? `${primaryLevelValue}%` : hasFuelLevel ? `${primaryLevelValue}%` : hasFuelWithCap ? `${primaryLevelValue}%` : hasFuelRemaining ? formatState(read("remaining_fuel"), hass) : "—";
    const quickLevelLabel = !hasSoc && cfg.fuel_level_display === "litres" && hasFuelRemaining
      ? formatState(read("remaining_fuel"), hass)
      : primaryLevelLabel;
    const quickLevelEntity = !hasSoc && cfg.fuel_level_display === "litres" && hasFuelRemaining
      ? remainingFuelEntity
      : primaryLevelEntity;
    const primaryLevelHasBar = hasSoc || hasFuelLevel || hasFuelWithCap;
    const primaryRangeState = hasRange ? read("range_total") : hasFuelRemaining ? read("remaining_fuel") : null;
    const primaryRangeEntity = hasRange ? rangeEntity : hasFuelRemaining ? remainingFuelEntity : "";
    const primaryRangeIcon = hasRange ? "mdi:arrow-left-right" : "mdi:gas-station";
    const primaryRangeText = primaryRangeState ? formatState(primaryRangeState, hass) : "—";

    // SECURED (double locked) is the most locked state and contains no "lock"
    const isLocked = (lockState.includes("lock") || lockState === "secured") && !lockState.includes("unlock");
    const doorsOverallKnown = doorsOverallRaw !== "";
    const doorsOverallOpen = doorsOverallRaw.includes("open");
    const doorsOverallSecured = doorsSecured(doorsOverallRaw);
    const chargingActive = hasCharging && isChargingActive(chargingState);

    const indicatorItems = [
      {
        icon: doorsOverallKnown ? "mdi:car-door" : "mdi:car-door-lock",
        stateClass: doorsOverallKnown
          ? (doorsOverallOpen ? "alert" : doorsOverallSecured ? "good" : "")
          : isLocked
            ? "good"
            : "alert",
        entity: doorsOverallEntity || lockEntity,
        title: doorsOverallKnown
          ? `${t("doors_overall")}: ${doorsOverallState}`
          : `${t("lock")}: ${isLocked ? t("locked") : t("unlocked")}`,
      },
      hasAlarm
        ? {
            icon: "mdi:shield-lock",
            stateClass: alarmIsActive ? "alert" : alarmIsArmed ? "good" : "ok",
            entity: alarmArmingEntity || alarmActiveEntity,
            title: alarmIsActive
              ? t("alarm_triggered")
              : `${t("alarm")}: ${alarmArmingLabel || t("unknown")}`,
          }
        : null,
      {
        icon: openWindows > 0 ? "mdi:car-windshield-outline" : "mdi:car-windshield",
        stateClass: openWindows > 0 && !isMoving && isLocked ? "alert" : openWindows > 0 || !windows.known ? "" : "good",
        entity: windowEntity,
        title: `${t("windows")}: ${
          openWindows > 0
            ? `${openWindows} ${t("windows_open_count")}`
            : windows.known
              ? t("windows_closed")
              : t("unknown")
        }`,
      },
      hasCharging
        ? {
            icon: "mdi:ev-station",
            stateClass: chargingActive ? "ok charging" : "",
            entity: chargingEntity,
            title: `${t("charging")}: ${
              chargingActive
                ? t("charging_active")
                : compactStateLabel(read("charging_state"), t)
            }`,
          }
        : lightsEntity
          ? {
              icon: "mdi:car-light-high",
              stateClass: lightsOn ? "ok" : "",
              entity: lightsEntity,
              title: `${t("lights")}: ${lightsOn ? t("lights_on") : t("lights_off")}`,
            }
          : null,	
      {
        icon: hoodOpen && tailgateOpen ? "mdi:car" : hoodOpen ? "mdi:engine-outline" : tailgateOpen ? "mdi:car-back" : "mdi:car",
        stateClass: (hoodOpen || tailgateOpen) && !isMoving && isLocked ? "alert" : (hoodOpen || tailgateOpen) ? "" : "good",
        entity: hoodOpen ? (hoodEntity || tailgateEntity) : tailgateOpen ? (tailgateEntity || hoodEntity) : (hoodEntity || tailgateEntity),
        title: hoodOpen && tailgateOpen ? t("hood_tailgate_open") : hoodOpen ? t("hood_open") : tailgateOpen ? t("tailgate_open") : t("hood_tailgate_closed"),
      },
    ].filter(Boolean);

    if (showIndicators) {
      const alertColor = cssColor(cfg.color_badge_alert);
      const goodColor = cssColor(cfg.color_badge_good);
      this._setHtml(indicatorsEl, `
        <div class="indicators">
          ${indicatorItems
            .map((item) => {
              const parts = (item.stateClass || "").split(" ");
              const customColor = parts.includes("alert") ? alertColor
                : parts.includes("good") ? goodColor
                : null;
              return iconBadge(item.icon, item.stateClass, item.entity, item.title, customColor);
            })
            .join("")}
        </div>
      `);
    } else {
      this._setHtml(indicatorsEl, "");
    }

    if (showRange && (primaryLevelState || primaryRangeState)) {
      // PHEV support: Show split range bar if both electric and fuel ranges are available
      if (isPHEV) {
        const socValue = clamp(Math.round(toNumberOrZero(socState)), 0, 100);
        const fuelLevelValue = clamp(Math.round(toNumberOrZero(read("fuel_level"))), 0, 100);
        const evRangeCurrent = toNumberOrZero(read("range_electric"));
        const fuelRangeCurrent = toNumberOrZero(read("range_fuel"));
        
        // Calculate max possible ranges (when at 100%)
        const evRangeMax = socValue > 0 ? (evRangeCurrent / socValue) * 100 : 0;
        const fuelRangeMax = fuelLevelValue > 0 ? (fuelRangeCurrent / fuelLevelValue) * 100 : 0;
        const totalMaxRange = evRangeMax + fuelRangeMax;
        
        // Calculate percentage of total max range that each current range represents
        const evRangePercent = totalMaxRange > 0 ? (evRangeCurrent / totalMaxRange) * 100 : 0;
        const fuelRangePercent = totalMaxRange > 0 ? (fuelRangeCurrent / totalMaxRange) * 100 : 0;
        
        const evRangeText = formatState(read("range_electric"), hass);
        const fuelRangeText = formatState(read("range_fuel"), hass);
        const totalRangeValue = Math.round(evRangeCurrent + fuelRangeCurrent);
        const totalRangeUnit = read("range_electric")?.attributes?.unit_of_measurement || "km";
        const totalRangeText = totalRangeValue > 0 ? `${totalRangeValue} ${totalRangeUnit}` : "—";
        const evBarColor = pickBarColor(socValue, cssColor(cfg.color_ev), cssColor(cfg.color_ev_low), cfg.low_threshold);
        const fuelBarColor = pickBarColor(fuelLevelValue, cssColor(cfg.color_fuel), cssColor(cfg.color_fuel_low), cfg.low_threshold);

        this._setHtml(rangeEl, `
          <div class="range-box phev">
            <div class="range-top">
              <div class="bar-wrap-unified ${chargingActive ? "charging" : ""}" data-entity-id="${escapeHtml(rangeEntity)}" title="${escapeHtml(t("total_range"))}: ${escapeHtml(totalRangeText)}">
                <div class="bar-segment-unified ev" style="width:${evRangePercent}%;${evBarColor ? ` background:${escapeHtml(evBarColor)};` : ""}" data-entity-id="${escapeHtml(rangeElectricEntity)}" title="${escapeHtml(t("ev"))}: ${escapeHtml(evRangeText)} (${socValue}%)"></div>
                <div class="bar-segment-unified fuel" style="width:${fuelRangePercent}%;${fuelBarColor ? ` background:${escapeHtml(fuelBarColor)};` : ""}" data-entity-id="${escapeHtml(rangeFuelEntity)}" title="${escapeHtml(t("fuel"))}: ${escapeHtml(fuelRangeText)} (${fuelLevelValue}%)"></div>
              </div>
              <div class="range-value" data-entity-id="${escapeHtml(rangeEntity)}" title="${escapeHtml(t("total_range"))}">
                <ha-icon icon="mdi:arrow-left-right"></ha-icon>
                <span>${escapeHtml(totalRangeText)}</span>
              </div>
            </div>
            <div class="range-split-labels">
              <div class="range-split-label ev" data-entity-id="${escapeHtml(rangeElectricEntity)}" title="${escapeHtml(rangeElectricEntity)}">
                <ha-icon icon="mdi:lightning-bolt"></ha-icon>
                <span>${escapeHtml(evRangeText)} (${socValue}%)</span>
              </div>
              <div class="range-split-label fuel" data-entity-id="${escapeHtml(rangeFuelEntity)}" title="${escapeHtml(rangeFuelEntity)}">
                <ha-icon icon="mdi:gas-station"></ha-icon>
                <span>${escapeHtml(fuelRangeText)} (${fuelLevelValue}%)</span>
              </div>
            </div>
          </div>
        `);
      } else if (primaryLevelHasBar) {
        // Standard display with progress bar (SOC, fuel %, or fuel litres with manual tank capacity)
        const barColor = hasSoc
          ? pickBarColor(primaryLevelValue, cssColor(cfg.color_ev), cssColor(cfg.color_ev_low), cfg.low_threshold)
          : pickBarColor(primaryLevelValue, cssColor(cfg.color_fuel), cssColor(cfg.color_fuel_low), cfg.low_threshold);
        this._setHtml(rangeEl, `
          <div class="range-box">
            <div class="range-top">
              <div class="bar-wrap ${chargingActive ? "charging" : ""}" data-entity-id="${escapeHtml(primaryLevelEntity)}" title="${escapeHtml(primaryLevelEntity)}"${barColor ? ` style="--tile-color:${escapeHtml(barColor)};"` : ""}>
                <div class="bar-level" style="width:${primaryLevelValue}%;"></div>
                <div class="energy-text">${escapeHtml(primaryLevelLabel)}</div>
              </div>
              <div class="range-value" data-entity-id="${escapeHtml(primaryRangeEntity)}" title="${escapeHtml(primaryRangeEntity)}">
                <ha-icon icon="${primaryRangeIcon}"></ha-icon>
                <span>${escapeHtml(primaryRangeText)}</span>
              </div>
            </div>
          </div>
        `);
      } else {
        // No percentage available — show range value only (no progress bar)
        this._setHtml(rangeEl, `
          <div class="range-box">
            <div class="range-top">
              <div class="range-value" data-entity-id="${escapeHtml(primaryRangeEntity)}" title="${escapeHtml(primaryRangeEntity)}">
                <ha-icon icon="${primaryRangeIcon}"></ha-icon>
                <span>${escapeHtml(primaryRangeText)}</span>
              </div>
            </div>
          </div>
        `);
      }
    } else {
      this._setHtml(rangeEl, "");
    }

    if (showImage && entities.image && hass?.states) {
      const imgState = hass.states[entities.image];
      const pic = imgState?.attributes?.entity_picture;
      this._setHtml(imageEl, pic
        ? `<div class="image ${chargingActive ? "charging" : ""}" data-entity-id="${escapeHtml(entities.image)}" title="${escapeHtml(entities.image)}"><img alt="${escapeHtml(vin)}" src="${escapeHtml(pic)}"></div>`
        : "");
    } else {
      this._setHtml(imageEl, "");
    }

    if (showMap) {
      this._renderMap(mapEl, hass, mapEntityId, mapHoursConfig(cfg), t);
    } else {
      this._dropMapCard();
      this._setHtml(mapEl, "");
    }

    if (showButtons) {
      const tireKeys = ["tire_fl", "tire_fr", "tire_rl", "tire_rr"];
      const tireLabels = { tire_fl: "FL", tire_fr: "FR", tire_rl: "RL", tire_rr: "RR" };
      const pressureToKpa = (v, u) => {
        const ul = (u || "").toLowerCase().trim();
        if (ul === "bar") return v * 100;
        if (ul === "psi") return v * 6.895;
        return v;
      };
      const kpaTo = (kpa, u) => {
        const ul = (u || "").toLowerCase().trim();
        if (ul === "bar") return kpa / 100;
        if (ul === "psi") return kpa / 6.895;
        return kpa;
      };
      const tireEntries = tireKeys
        .map((key) => {
          const obj = read(key);
          const value = toNumberOrZero(obj);
          const unit = obj?.attributes?.unit_of_measurement || "";
          return { key, value, unit, kpa: pressureToKpa(value, unit) };
        })
        .filter((t) => t.value > 0);
      const displayUnit = tireEntries.length ? tireEntries[0].unit : "";
      const tireAvgKpa = tireEntries.length
        ? tireEntries.reduce((a, b) => a + b.kpa, 0) / tireEntries.length
        : 0;
      const lowTire = tireEntries.length >= 2
        ? tireEntries.find((t) => t.kpa < tireAvgKpa * 0.8)
        : null;
      const tireAlert = lowTire !== null && lowTire !== undefined;
      const formatPressure = (v) => v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
      const tireAvgDisplay = kpaTo(tireAvgKpa, displayUnit);
      const tireValue = tireAlert
        ? `${formatPressure(lowTire.value)} ${lowTire.unit}`.trim()
        : tireAvgDisplay > 0
          ? `${formatPressure(tireAvgDisplay)} ${displayUnit}`.trim()
          : "—";
      const tireEntity = tireAlert
        ? (entities[lowTire.key] || "")
        : (entities.tire_fl || entities.tire_fr || entities.tire_rl || entities.tire_rr || "");

      const allQuickItems = [
        {
          key: "location",
          icon: "mdi:map-marker",
          label: t("location"),
          value: humanizeLocationState(read("device_tracker")?.state, t),
          entity: entities.device_tracker || "",
        },
        {
          key: "range",
          icon: hasRange ? "mdi:arrow-left-right" : "mdi:gas-station",
          label: hasRange ? t("range") : t("fuel"),
          value: primaryRangeText,
          entity: primaryRangeEntity,
        },
        {
          key: "motion",
          icon: "mdi:motion-sensor",
          label: t("motion"),
          value: motionKnown ? (isMoving ? t("moving") : t("parked")) : "—",
          entity: motionEntity || "",
        },
        hasCharging
          ? {
              key: "charging",
              icon: "mdi:ev-station",
              label: t("charging"),
              value: humanizeStateValue(chargingState, t),
              entity: entities.charging_state || "",
            }
          : {
              key: "charging",
              icon: "mdi:fuel",
              label: t("level"),
              value: quickLevelLabel,
              entity: quickLevelEntity,
            },
        tireEntries.length
          ? {
              key: "tires",
              icon: "mdi:car-tire-alert",
              label: tireAlert ? `${t("tire")} ${tireLabels[lowTire.key]}` : t("tires"),
              value: tireValue,
              entity: tireEntity,
              alert: tireAlert,
            }
          : null,
        {
          key: "mileage",
          icon: "mdi:counter",
          label: t("mileage"),
          value: formatState(read("mileage"), hass),
          entity: entities.mileage || "",
        },
      ].filter((item) => item && firstDefined(item.entity, item.value) !== "");

      const selectedQuickKeys = Array.isArray(cfg.quick_tiles) && cfg.quick_tiles.length
        ? cfg.quick_tiles
        : DEFAULT_QUICK_TILES;
      const quickItems = selectedQuickKeys
        .map((k) => allQuickItems.find((item) => item.key === k))
        .filter(Boolean);

      this._setHtml(
        buttonsEl,
        tileGridWithAdditional(
          quickItems.map((item) => ({ ...item, cls: item.alert ? "alert" : "" })),
          additionalItems
        )
      );
    } else {
      this._setHtml(buttonsEl, "");
    }

    const leasingEl = this.shadowRoot.getElementById("leasing");
    const leasingEntityId = typeof cfg.leasing_entity === "string" ? cfg.leasing_entity : "";
    if (leasingEntityId) {
      const leaseState = hass?.states?.[leasingEntityId];
      const leaseAvailable = hasUsableState(leaseState);
      const attr = (key) => (leaseAvailable ? attrNumber(leaseState, key) : NaN);
      const daysRemaining = attr("days_remaining");
      const monthsRemaining = attr("months_remaining");
      const monthlyRemaining = attr("monthly_remaining");
      const monthlyAverage = attr("monthly_average");
      const deviation = attr("deviation");
      const drivenKm = attr("actual");
      const targetKm = attr("target");
      const projectedDelta = leaseAvailable ? Number(leaseState.state) : NaN;
      const projectedCost = attr("projected_cost");
      const distanceUnit = leaseState?.attributes?.unit_of_measurement || "km";
      const currency = hass?.config?.currency || "EUR";
      const projectedDirection = leaseDeltaClass(projectedDelta);
      const costDirection = leaseDeltaClass(projectedCost);
      const plainDistance = (value) =>
        Number.isFinite(value) ? `${Math.round(value).toLocaleString()} ${distanceUnit}` : "—";
      const tileDefs = {
        lease_remaining: {
          icon: "mdi:calendar-clock",
          label: t("lease_remaining"),
          value: formatLeaseRemaining(daysRemaining, monthsRemaining, t),
          cls: "",
        },
        monthly_budget: {
          icon: "mdi:speedometer",
          label: t("monthly_budget"),
          value: plainDistance(monthlyRemaining),
          cls: Number.isFinite(monthlyRemaining) && monthlyRemaining < 0 ? "alert" : "",
        },
        monthly_average: {
          icon: "mdi:chart-timeline-variant",
          label: t("monthly_average"),
          value: plainDistance(monthlyAverage),
          cls: "",
        },
        km_balance: {
          icon: "mdi:map-marker-distance",
          label: t("km_balance"),
          value: formatSignedDistance(deviation, distanceUnit),
          cls: leaseDeltaClass(deviation),
        },
        driven: {
          icon: "mdi:counter",
          label: t("driven"),
          value: plainDistance(drivenKm),
          cls: "",
        },
        target: {
          icon: "mdi:bullseye-arrow",
          label: t("target_today"),
          value: plainDistance(targetKm),
          cls: "",
        },
        total: {
          icon: "mdi:road-variant",
          label: t("total_distance"),
          value: plainDistance(attr("total_distance")),
          cls: "",
        },
        lease_start: {
          icon: "mdi:calendar-start",
          label: t("lease_start"),
          value: formatLeaseDate(leaseState?.attributes?.lease_start, lang),
          cls: "",
        },
        lease_end: {
          icon: "mdi:calendar-end",
          label: t("lease_end"),
          value: formatLeaseDate(leaseState?.attributes?.lease_end, lang),
          cls: "",
        },
        projected: {
          icon: "mdi:chart-line",
          // Directional label ("excess"/"under") carries the sign, so the value goes unsigned;
          // neutral/unknown keeps the generic label with the signed value.
          label: projectedDirection === "alert" ? t("excess_km") : projectedDirection === "good" ? t("shortfall_km") : t("projected_at_end"),
          value: projectedDirection ? formatAbsDistance(projectedDelta, distanceUnit) : formatSignedDistance(projectedDelta, distanceUnit),
          cls: projectedDirection,
        },
        cost: {
          icon: "mdi:cash",
          label: costDirection === "alert" ? t("payment_due") : costDirection === "good" ? t("refund") : t("cost_refund"),
          value: costDirection ? formatLeaseCost(Math.abs(projectedCost), currency) : formatLeaseCost(projectedCost, currency),
          cls: costDirection,
        },
      };
      const selectedTiles = Array.isArray(cfg.leasing_tiles) && cfg.leasing_tiles.length
        ? cfg.leasing_tiles.filter((key) => hasOwn(tileDefs, key))
        : DEFAULT_LEASE_TILES;
      const leasingItems = selectedTiles.map((key) => tileDefs[key]);
      this._setHtml(
        leasingEl,
        tileGrid(leasingItems.map((item) => ({ ...item, entity: leasingEntityId })))
      );
    } else {
      this._setHtml(leasingEl, "");
    }

    const additionalEl = this.shadowRoot.getElementById("additional_cards");
    // Keep extras visible even when the built-in quick tiles are disabled.
    // With quick tiles enabled, both kinds already share the #buttons grid.
    this._setHtml(additionalEl, !showButtons && additionalItems.length ? tileGrid(additionalItems) : "");
  }

  _renderMessage(message) {
    if (!this.shadowRoot) return;

    const nameEl = this._nameEl;
    const vinEl = this.shadowRoot.getElementById("vin");
    const indicatorsEl = this.shadowRoot.getElementById("indicators");
    const rangeEl = this.shadowRoot.getElementById("range_info");
    const imageEl = this.shadowRoot.getElementById("images");
    const mapEl = this.shadowRoot.getElementById("mini_map");
    const buttonsEl = this.shadowRoot.getElementById("buttons");
    const leasingEl = this.shadowRoot.getElementById("leasing");
    const additionalEl = this.shadowRoot.getElementById("additional_cards");

    this._setTitleVisible(true);
    nameEl.textContent = "BMW CarData";
    vinEl.textContent = message;
    this._setHtml(indicatorsEl, "");
    this._setHtml(rangeEl, "");
    this._setHtml(imageEl, "");
    this._dropMapCard();
    this._setHtml(mapEl, "");
    this._setHtml(buttonsEl, "");
    this._setHtml(leasingEl, "");
    this._setHtml(additionalEl, "");
  }
}

if (!customElements.get(CARD_TAG)) {
  customElements.define(CARD_TAG, BmwCardataVehicleCard);
}

const cards = ensureCustomCardsArray();
if (!cards.some((c) => c && c.type === CARD_TAG)) {
  cards.push({
    type: CARD_TAG,
    name: "BMW CarData Vehicle",
    description: "BMW-style vehicle card with indicators, SOC/range, map and quick info",
    preview: true,
  });
}

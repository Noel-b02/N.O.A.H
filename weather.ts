// Real forecasts for weather questions, from Open-Meteo (free, no API key).
// Web search only ever gave Noah result snippets ("turning briefly colder
// before changeable conditions return"), never the numbers, so "what's the
// high tomorrow?" or "chance of rain?" could only be answered with "check the
// Met Office link". This gets the actual figures: daily high/low, chance of
// rain, rainfall, wind, plus 3-hourly detail for today and tomorrow.
//
// Only the place name (for geocoding) and its coordinates are sent.

const FETCH_TIMEOUT_MS = 8000;

// WMO weather interpretation codes, as used by Open-Meteo.
const WEATHER_CODES: Record<number, string> = {
  0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
  45: "fog", 48: "freezing fog",
  51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "light freezing drizzle", 57: "freezing drizzle",
  61: "light rain", 63: "rain", 65: "heavy rain", 66: "light freezing rain", 67: "freezing rain",
  71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
  80: "light showers", 81: "showers", 82: "heavy showers", 85: "light snow showers", 86: "heavy snow showers",
  95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with heavy hail",
};
const describe = (code: number) => WEATHER_CODES[code] ?? "mixed conditions";

async function getJson(url: string): Promise<any> {
  const res = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export interface WeatherReport {
  place: string;   // e.g. "Belfast, Northern Ireland, United Kingdom"
  text: string;    // forecast block for the prompt
}

// Returns null if the place can't be found or Open-Meteo can't be reached.
export async function getWeatherReport(placeQuery: string): Promise<WeatherReport | null> {
  try {
    // The geocoder matches a bare place name; "Belfast, NI" finds nothing.
    const name = placeQuery.split(",")[0].trim();
    const geo = await getJson(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(name)}&count=1&language=en&format=json`);
    const loc = geo?.results?.[0];
    if (!loc) return null;
    const place = [loc.name, loc.admin1, loc.country].filter((p, i, all) => p && all.indexOf(p) === i).join(", ");

    const f = await getJson(
      `https://api.open-meteo.com/v1/forecast?latitude=${loc.latitude}&longitude=${loc.longitude}` +
      `&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation` +
      `&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max,wind_gusts_10m_max,sunrise,sunset` +
      `&hourly=temperature_2m,precipitation_probability,weather_code` +
      `&timezone=auto&forecast_days=7&wind_speed_unit=mph`
    );

    const round = (n: number) => Math.round(n);
    const dayLabel = (isoDate: string, i: number) => {
      const d = new Date(`${isoDate}T12:00:00Z`).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "short", timeZone: "UTC" });
      return i === 0 ? `Today (${d})` : i === 1 ? `Tomorrow (${d})` : d;
    };

    const lines: string[] = [];
    const c = f.current;
    if (c) {
      lines.push(`Right now (${c.time.slice(11, 16)} local time): ${round(c.temperature_2m)}°C, feels like ${round(c.apparent_temperature)}°C, ${describe(c.weather_code)}, wind ${round(c.wind_speed_10m)} mph.`);
    }

    const d = f.daily;
    for (let i = 0; i < d.time.length; i++) {
      lines.push(
        `${dayLabel(d.time[i], i)}: ${describe(d.weather_code[i])}, high ${round(d.temperature_2m_max[i])}°C, low ${round(d.temperature_2m_min[i])}°C, ` +
        `${d.precipitation_probability_max[i] ?? "?"}% chance of rain (${d.precipitation_sum[i]} mm), ` +
        `wind up to ${round(d.wind_speed_10m_max[i])} mph (gusts ${round(d.wind_gusts_10m_max[i])} mph), ` +
        `sunrise ${d.sunrise[i].slice(11, 16)}, sunset ${d.sunset[i].slice(11, 16)}.`
      );
    }

    // 3-hourly detail for today and tomorrow ("will it rain this evening?").
    const h = f.hourly;
    for (let day = 0; day < 2 && day < d.time.length; day++) {
      const slots: string[] = [];
      for (let k = 0; k < h.time.length; k++) {
        const t: string = h.time[k];
        if (!t.startsWith(d.time[day])) continue;
        const hour = Number(t.slice(11, 13));
        if (hour % 3 !== 0 || hour < 6) continue;
        slots.push(`${t.slice(11, 16)} ${round(h.temperature_2m[k])}°C ${h.precipitation_probability[k]}% rain ${describe(h.weather_code[k])}`);
      }
      if (slots.length) lines.push(`${day === 0 ? "Today" : "Tomorrow"} by the hour: ${slots.join("; ")}.`);
    }

    return { place, text: lines.join("\n") };
  } catch (err: any) {
    console.warn("[weather] Open-Meteo request failed:", err.message);
    return null;
  }
}

// A place named in the message: "weather in Glasgow", "forecast for New
// York tomorrow". Voice transcription capitalises place names, so only
// capitalised words count — "in the morning" / "for tomorrow" don't.
const NOT_PLACES = /^(the|a|my|this|that|today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|celsius|fahrenheit|general|detail|noah)$/i;
export function placeFromMessage(message: string): string | null {
  const re = /\b(?:in|for|at|around|near|over)\s+([A-Z][\w'’.-]*(?:\s+(?:[A-Z][\w'’.-]*|upon|on|de|la|del|of)){0,3})/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(message)) !== null) {
    const words = m[1].split(/\s+/);
    // Drop trailing non-place words: "New York on (Saturday)", "Paris (Tomorrow)".
    while (words.length && (NOT_PLACES.test(words[words.length - 1]) || /^[a-z]/.test(words[words.length - 1]))) words.pop();
    if (words.length && !NOT_PLACES.test(words[0])) return words.join(" ");
  }
  return null;
}

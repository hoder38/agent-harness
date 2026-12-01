"""Open-Meteo forecasts (no API key; api.open-meteo.com allowlisted): the morning brief (phase 11) and chat
weather answers (grounded `cite_research`)."""
from typing import Any

import httpx

URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes (Open-Meteo `weather_code`)
WMO = {0: "晴", 1: "晴時多雲", 2: "多雲", 3: "陰", 45: "霧", 48: "霧", 51: "毛毛雨", 53: "毛毛雨", 55: "毛毛雨",
       56: "凍毛毛雨", 57: "凍毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨", 66: "凍雨", 67: "凍雨", 71: "小雪",
       73: "中雪", 75: "大雪", 77: "雪粒", 80: "陣雨", 81: "陣雨", 82: "強陣雨", 85: "陣雪", 86: "陣雪",
       95: "雷雨", 96: "雷雨伴冰雹", 99: "雷雨伴冰雹"}


def line(name: str, daily: dict[str, Any]) -> str:
    code = int(daily["weather_code"][0])
    lo, hi = round(daily["temperature_2m_min"][0]), round(daily["temperature_2m_max"][0])
    rain = daily.get("precipitation_probability_max", [None])[0]
    text = f"{name} {WMO.get(code, '—')} {lo}–{hi}°C"
    return text + (f" 降雨 {rain}%" if rain is not None else "") + (" ☂️" if (rain or 0) >= 50 else "")


def _f(v: Any, unit: str = "") -> str:
    return "—" if v is None else f"{round(v)}{unit}"


def forecast_text(name: str, data: dict[str, Any]) -> str:
    """Plain-text forecast (now, next 24 h every 3 h, 7 days) that the chat model answers from."""
    cur, hourly, daily = data.get("current") or {}, data.get("hourly") or {}, data.get("daily") or {}
    out = [f"Open-Meteo forecast for {name} ({data.get('latitude')}, {data.get('longitude')}), times Asia/Taipei."]
    if cur:
        out.append(f"Now ({cur.get('time', '').replace('T', ' ')}): {WMO.get(cur.get('weather_code'), '—')} "
                   f"{_f(cur.get('temperature_2m'), '°C')} (feels {_f(cur.get('apparent_temperature'), '°C')}), "
                   f"humidity {_f(cur.get('relative_humidity_2m'), '%')}, wind {_f(cur.get('wind_speed_10m'))} km/h, "
                   f"rain {cur.get('precipitation', 0)} mm")
    times = hourly.get("time") or []
    if times:
        out.append("Next 24 h:")
        for i in range(0, len(times), 3):
            out.append(f"- {times[i].replace('T', ' ')} {WMO.get(hourly['weather_code'][i], '—')} "
                       f"{_f(hourly['temperature_2m'][i], '°C')}, rain chance "
                       f"{_f(hourly['precipitation_probability'][i], '%')}")
    days = daily.get("time") or []
    if days:
        out.append("Daily:")
        for i, d in enumerate(days):
            out.append(f"- {d} {WMO.get(daily['weather_code'][i], '—')} {_f(daily['temperature_2m_min'][i])}–"
                       f"{_f(daily['temperature_2m_max'][i], '°C')}, rain chance "
                       f"{_f(daily['precipitation_probability_max'][i], '%')}, UV {_f(daily['uv_index_max'][i])}")
    return "\n".join(out)


async def forecast(name: str, lat: float, lon: float, timeout_s: float = 8) -> str:
    """Forecast text for one place, for chat answers (grounded `cite_research`). Raises on HTTP errors."""
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        resp = await http.get(URL, params={
            "latitude": lat, "longitude": lon, "timezone": "Asia/Taipei", "forecast_days": 7, "forecast_hours": 24,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,"
                       "precipitation",
            "hourly": "temperature_2m,precipitation_probability,weather_code",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max"})
        resp.raise_for_status()
        return forecast_text(name, resp.json())


async def today(places: list[dict[str, Any]], timeout_s: float = 10) -> list[str]:
    """One line per place; a place whose forecast fails says so instead of failing the brief."""
    out = []
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        for p in places:
            try:
                resp = await http.get(URL, params={
                    "latitude": p["lat"], "longitude": p["lon"], "timezone": "Asia/Taipei", "forecast_days": 1,
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"})
                resp.raise_for_status()
                out.append(line(p["name"], resp.json()["daily"]))
            except Exception as e:  # noqa: BLE001
                out.append(f"{p['name']} 天氣暫時無法取得 ({type(e).__name__})")
    return out

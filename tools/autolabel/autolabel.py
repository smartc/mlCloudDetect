#!/usr/bin/env python3
"""Auto-label mlCloudDetect training frames as Clear / Cloudy / Hold.

Ground truth, finest available first:
  minute  - indi-allsky star counts (live DB + backups) and CloudRoll IR readings,
            evaluated over a +/-WINDOW minute window around the frame
  hour    - Home Assistant hourly long-term statistics (min/max over the clock hour)

Night rule (both sources must agree; anything uncertain -> Hold):
  stars:  clear if min >= S_CLEAR;  cloudy if max <= S_CLOUDY with moon down and sun < -18
  IR:     excess = (ambient - sky) - 0.58 * ambient
          clear if min excess >= X_CLEAR;  cloudy if max excess <= X_CLOUDY
  Clear  = stars clear AND IR clear
  Cloudy = one source cloudy and the other not clear
Day rule (IR only, stricter): Clear if min excess >= XD_CLEAR, Cloudy if max excess <= XD_CLOUDY.

Writes hardlinks into OUT/{night,day}/{Clear,Cloudy,Hold}/ and OUT/manifest.csv.
"""
import argparse, csv, datetime as dt, glob, gzip, json, os, sqlite3, sys
from bisect import bisect_left, bisect_right
from zoneinfo import ZoneInfo

import ephem

UTC = dt.timezone.utc
LAT = LON = None     # set from config.toml [observatory]
TZ = None            # time zone of the indi-allsky machine (its DB stores local times)
# Home Assistant statistic ids (fetch_ha_stats.py output)
HA_STARS = 'sensor.skypi_allsky_stars'
HA_AMBIENT = 'sensor.observatory_sky_conditions_ambient_temperature'
HA_SKY = 'sensor.observatory_sky_conditions_sky_temperature'

# Night thresholds by month: (S_CLEAR, X_CLEAR, X_CLOUDY). Warm, humid summer nights have a much
# lower clear-sky IR excess than the -3..22 C fit, and short twilight nights give fewer stars.
COLD, SHOULDER, WARM = (800, 26.0, 15.0), (600, 20.0, 10.0), (600, 15.0, 6.0)
NIGHT_BY_MONTH = {1: COLD, 2: COLD, 3: COLD, 4: SHOULDER, 5: WARM, 6: WARM, 7: WARM, 8: WARM,
                  9: SHOULDER, 10: COLD, 11: COLD, 12: COLD}
S_CLOUDY = 50
MOON_UP_STAR_FACTOR = 0.65
XD_CLEAR, XD_CLOUDY = 28.0, 12.0
WINDOW = 15  # minutes either side
AMB_SLOPE = 0.58


def observatory_location(path):
    """[observatory] latitude/longitude from config.toml (tomllib needs Python 3.11+)."""
    try:
        import tomllib
        obs = tomllib.load(open(path, 'rb'))['observatory']
        return str(obs['latitude']), str(obs['longitude'])
    except ImportError:
        import re
        text = open(path).read()
        section = re.search(r'^\[observatory\](.*?)(?=^\[|\Z)', text, re.S | re.M).group(1)
        get = lambda k: re.search(rf'^\s*{k}\s*=\s*([-0-9.]+)', section, re.M).group(1)
        return get('latitude'), get('longitude')


def excess(amb, sky):
    return amb - sky - AMB_SLOPE * amb


class Series:
    """Sorted (time, value) series with window min/max."""
    def __init__(self, pts):
        pts = sorted(pts)
        self.t = [p[0] for p in pts]
        self.v = [p[1] for p in pts]

    def window(self, lo, hi):
        i, j = bisect_left(self.t, lo), bisect_right(self.t, hi)
        return self.v[i:j]


def load_stars(dbs):
    pts = {}
    for db in dbs:
        con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        for cd, stars in con.execute('select createDate, stars from image where stars is not null'):
            t = dt.datetime.fromisoformat(cd).replace(tzinfo=TZ).astimezone(UTC)
            pts[t] = stars
        con.close()
    return Series(pts.items())


def load_ir(readings_dir):
    pts = []
    for f in sorted(glob.glob(f'{readings_dir}/*.jsonl*')):
        op = gzip.open if f.endswith('.gz') else open
        with op(f, 'rt') as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                amb, sky = r.get('ambient'), r.get('sky')
                if amb is None or sky is None:
                    continue
                t = dt.datetime.fromisoformat(r['time']).astimezone(UTC)
                pts.append((t, (amb, sky)))
    return Series(pts)


def load_ha(path):
    d = json.load(open(path))
    def hourly(eid):
        return {dt.datetime.fromtimestamp(e['start'] / 1000, UTC): e for e in d.get(eid, [])}
    return hourly(HA_STARS), hourly(HA_AMBIENT), hourly(HA_SKY)


def moon_sun_alt(t):
    o = ephem.Observer(); o.lat, o.lon = LAT, LON; o.date = t.replace(tzinfo=None)
    m, s = ephem.Moon(o), ephem.Sun(o)
    return round(float(m.alt) * 57.2958, 1), round(float(s.alt) * 57.2958, 1)


def features(t, stars, ir, ha):
    """Return (source, smin, smax, xmin, xmax)."""
    lo, hi = t - dt.timedelta(minutes=WINDOW), t + dt.timedelta(minutes=WINDOW)
    s = stars.window(lo, hi)
    x = [excess(a, k) for a, k in ir.window(lo, hi)]
    src = []
    smin = smax = xmin = xmax = None
    # need reasonable coverage of the window (>= 10 samples ~ 1 per 3 min) to trust minute data
    if len(s) >= 10:
        smin, smax = min(s), max(s); src.append('stars:min')
    if len(x) >= 10:
        xmin, xmax = min(x), max(x); src.append('ir:min')
    h = t.replace(minute=0, second=0, microsecond=0)
    hs, ha_amb, ha_sky = ha
    if smin is None and h in hs and hs[h]['min'] is not None:
        smin, smax = hs[h]['min'], hs[h]['max']; src.append('stars:hour')
    if xmin is None and h in ha_amb and h in ha_sky and None not in (ha_amb[h]['min'], ha_sky[h]['max']):
        a, k = ha_amb[h], ha_sky[h]
        # conservative bounds on the hour's excess
        # ambient drifts slowly; the sky temperature carries the cloud signal
        xmin = excess(a['mean'], k['max'])
        xmax = excess(a['mean'], k['min'])
        src.append('ir:hour')
    return '+'.join(src), smin, smax, xmin, xmax


def decide(period, smin, smax, xmin, xmax, moon, sun, month):
    if period == 'day':
        if xmin is None:
            return 'Hold', 'no IR'
        if xmin >= XD_CLEAR:
            return 'Clear', 'IR clear'
        if xmax <= XD_CLOUDY:
            return 'Cloudy', 'IR cloudy'
        return 'Hold', 'IR in between'
    s_clear, x_clear, x_cloudy = NIGHT_BY_MONTH[month]
    if moon >= 0:  # moonlight washes out faint stars; checked against CloudRoll hand labels
        s_clear *= MOON_UP_STAR_FACTOR
    st = '?' if smin is None else ('clear' if smin >= s_clear else
          'cloudy' if (smax <= S_CLOUDY and moon < 0 and sun < -12) else 'mid')
    irv = '?' if xmin is None else ('clear' if xmin >= x_clear else 'cloudy' if xmax <= x_cloudy else 'mid')
    if st == 'clear' and irv == 'clear':
        return 'Clear', 'stars+IR clear'
    if 'cloudy' in (st, irv) and 'clear' not in (st, irv):
        return 'Cloudy', f'stars {st} / IR {irv}'
    return 'Hold', f'stars {st} / IR {irv}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True, help='training_data dir (daytime/, nighttime/)')
    ap.add_argument('--logs', help='dir with daytime/ and nighttime/ capture_log.json (default: --frames)')
    ap.add_argument('--dbs', nargs='+', required=True)
    ap.add_argument('--readings', required=True)
    ap.add_argument('--ha', required=True)
    ap.add_argument('--out')
    ap.add_argument('--config', default=os.path.join(os.path.dirname(__file__), '..', '..', 'config.toml'),
                    help='mlCloudDetect config.toml, for the observatory latitude/longitude')
    ap.add_argument('--tz', help='IANA time zone of the indi-allsky machine (default: this machine\'s)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--rows-json', help='also write all rows as JSON (for contact_sheet.py)')
    a = ap.parse_args()
    global LAT, LON, TZ
    LAT, LON = observatory_location(a.config)
    TZ = ZoneInfo(a.tz) if a.tz else dt.datetime.now().astimezone().tzinfo
    stars, ir, ha = load_stars(a.dbs), load_ir(a.readings), load_ha(a.ha)
    print(f'stars: {len(stars.t)} pts {stars.t[0]:%F}..{stars.t[-1]:%F}; IR: {len(ir.t)} pts {ir.t[0]:%F}..{ir.t[-1]:%F}', file=sys.stderr)
    rows = []
    for sub, period in (('nighttime', 'night'), ('daytime', 'day')):
        for e in json.load(open(os.path.join(a.logs or a.frames, sub, 'capture_log.json'))):
            t = dt.datetime.fromisoformat(e['timestamp']).astimezone(UTC)
            moon, sun = moon_sun_alt(t)
            src, smin, smax, xmin, xmax = features(t, stars, ir, ha)
            label, why = decide(period, smin, smax, xmin, xmax, moon, sun, t.astimezone(TZ).month)
            r = lambda v: None if v is None else round(v, 1)
            rows.append(dict(file=f'{sub}/{e["filename"]}', period=period, label=label, reason=why, source=src,
                             stars_min=smin, stars_max=smax, x_min=r(xmin), x_max=r(xmax), moon_alt=moon, sun_alt=sun,
                             model_class=e.get('class_name'), model_conf=e.get('confidence'), time=t.isoformat()))
    if a.out and not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        missing = 0
        for row in rows:
            src = os.path.join(a.frames, row['file'])
            dst = os.path.join(a.out, row['period'], row['label'], os.path.basename(row['file']))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(src):
                missing += 1; continue
            if not os.path.exists(dst):
                os.link(src, dst)
        with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f'missing source files: {missing}', file=sys.stderr)
    if a.rows_json:
        json.dump(rows, open(a.rows_json, 'w'))
    from collections import Counter
    c = Counter((r['period'], r['label']) for r in rows)
    for k in sorted(c):
        print(k, c[k])


if __name__ == '__main__':
    main()

"""Fetch hourly HA long-term statistics for sky entities.

usage: fetch_ha_stats.py OUT.json CLOUDROLL_CONFIG [START_ISO] [END_ISO]
CLOUDROLL_CONFIG is a JSON file with homeassistant.url and homeassistant.token_file.
"""
import asyncio, datetime as dt, json, sys, websockets, pathlib
CONF = pathlib.Path(sys.argv[2]).expanduser()
cfg = json.load(open(CONF))['homeassistant']
START = sys.argv[3] if len(sys.argv) > 3 else '2026-03-01T00:00:00Z'
END = sys.argv[4] if len(sys.argv) > 4 else dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
tf = pathlib.Path(cfg["token_file"]).expanduser(); tf = tf if tf.is_absolute() else CONF.parent / tf
token = tf.read_text().strip()
url = cfg['url'].replace('https','wss') + '/api/websocket'
async def main():
    async with websockets.connect(url, max_size=None) as ws:
        await ws.recv(); await ws.send(json.dumps({'type':'auth','access_token':token})); print(json.loads(await ws.recv())['type'])
        await ws.send(json.dumps({'id':1,'type':'recorder/list_statistic_ids','statistic_type':'mean'}))
        r = json.loads(await ws.recv())['result']
        ids = [x['statistic_id'] for x in r if any(k in x['statistic_id'] for k in ('skypi','sky','cloud','skycon'))]
        print(ids)
        await ws.send(json.dumps({'id':2,'type':'recorder/statistics_during_period','start_time':START,'end_time':END,'statistic_ids':ids,'period':'hour','types':['mean','min','max']}))
        r = json.loads(await ws.recv())['result']
        out = pathlib.Path(sys.argv[1]); out.write_text(json.dumps(r))
        for k,v in r.items():
            print(k, len(v), v[0]['start'] if v else None, v[-1]['start'] if v else None)
asyncio.run(main())

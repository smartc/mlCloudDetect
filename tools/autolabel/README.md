# Auto-labelling training frames

Labels the frames that the service's `[training]` capture saves (`training_data/{daytime,nighttime}`)
as **Clear**, **Cloudy** or **Hold**. The labels come from independent sensors, not from the
model's own guess:

* **Star counts** from indi-allsky: the live DB plus its backups give per-image counts; Home Assistant's
  hourly long-term statistics cover older frames.
* **IR sky temperature** from a SkyConditions sensor: per-minute readings (CloudRoll readings files) or
  HA hourly statistics. Uses the excess Δ − 0.58 × ambient, where Δ = ambient − sky.

Night frames are Clear only when stars and IR both say clear over ±15 min (or the whole hour for
HA data). Thresholds depend on the season and drop when the moon is up. Daytime uses IR alone and is
much less reliable. Anything uncertain goes to Hold, for hand labelling later. Thin and partly cloudy
skies count as Cloudy; the model stays binary.

## Steps

```bash
# 1. Hourly HA statistics (needs `pip install websockets`)
python tools/autolabel/fetch_ha_stats.py ha_stats.json path/to/cloudroll/config.json

# 2. Label (needs `pip install ephem`). Writes hardlinks into OUT/{night,day}/{Clear,Cloudy,Hold}/ and OUT/manifest.csv
python tools/autolabel/autolabel.py --frames training_data --dbs indi-allsky*.sqlite \
    --readings path/to/cloudroll/data/readings --ha ha_stats.json --config config.toml \
    --tz <allsky machine time zone> --out autolabel_out --rows-json rows.json

# 3. Spot-check a random sample (needs pillow)
FRAMES_DIR=training_data python tools/autolabel/contact_sheet.py rows.json clear.jpg 16 1 "r['label']=='Clear'"

# 4. Build the ImageFolder set for train_model.py (Hold is skipped; hand-sorted Clear/Cloudy folders can be added)
python tools/autolabel/build_dataset.py --autolabel autolabel_out --samples samples/night samples/day --out dataset

# 5. Train on a GPU machine, then compare against the current model
python train_model.py --data dataset --output model.YYYYMMDD.onnx --unfreeze --epochs 25 --lr 0.0005 --patience 6
python tools/autolabel/eval_models.py --models model.OLD.onnx model.YYYYMMDD.onnx --heldout dataset \
    --sets handlabels=path/to/hand_labelled --thresholds 0.5 0.9
```

On Windows, set `PYTHONUTF8=1` before training: the ONNX exporter prints characters that the default
console encoding can't print, and the export fails.

Deploy with `switch_model.sh <YYYYMMDD>` in the install directory. It repoints `model.onnx` and
restarts the service; run it with the old date to roll back.

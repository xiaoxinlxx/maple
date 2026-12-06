# Porting notes: MapleStoryAutoLevelUp-CN

Reference source is extracted under `../reference/MapleStoryAutoLevelUp-CN`. Its LICENSE is MIT; retain its copyright/license notice if any source is copied or modified. This prototype currently uses it as an architectural reference.

## What the reference actually does

- Player identity in the reference: match a user-captured nameplate template against the game frame, then apply a configured offset. The current HGB bundle also has left/right hat templates and its launch log indicates a hat threshold; the prototype now combines its nameplate identity match with a nearby hat match.
- Map position: detect the minimap ROI, threshold the yellow player dot, then match the current minimap terrain against a full-map image. The resulting map origin plus the dot position gives map coordinates.
- Monsters: compare captured monster image templates; it is not YOLO in this fork.
- Navigation: route images encode walk/jump/attack actions as colored pixels; a separate home route recovers from leaving the patrol route.
- Input: the prototype now uses `interception-python` for keyboard and mouse output, matching the reference's Interception path. Installing the Python package does not install the system driver. Driver installation is a separate administrator-level operation and has not been performed here.

## Existing workspace assets

The current HGB bundle has map metadata/geometry under `maps/`, route assets under `routes/`, template screenshots under `monster/`, and trained YOLO weights under `runs/`. The downloaded source ZIP intentionally has empty `minimaps/`, `monster/`, and `nametag/` user-resource folders. These are not drop-in compatible by folder names alone:

- `maps/<id>/map.yaml` is not the reference's `config/config_data.yaml` map registration.
- HGB `routes/<route>/route.yaml` describes a standalone route canvas; the reference expects a minimap canvas plus route action-color image(s).
- Existing HGB YOLO `.pt` weights cannot be used as screenshot-template PNGs. A YOLO detector adapter would be a deliberate change to the reference monster detector interface.
- The HGB map folder inspected so far does not contain a captured minimap background or character nameplate template, which the reference localization needs.

## Safe next integration slice

1. Keep the downloaded project intact as reference.
2. Create a separate compatibility layer that imports an HGB map ID and route metadata without overwriting user files.
3. Capture/clean a minimap template and a nameplate template from the target client; validate the player-dot and map-origin transform in a read-only preview.
4. Add YOLO as an optional detector behind a common detection interface, keeping the reference template detector available.
5. Only after coordinate validation, connect route decisions to the input adapter. Input stays explicitly disabled during localization calibration.

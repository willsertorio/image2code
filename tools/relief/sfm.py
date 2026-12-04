import pycolmap, sys, pathlib, shutil, numpy as np
img = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
db = out / 'db.db'
pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=pycolmap.ImageReaderOptions(camera_model='SIMPLE_PINHOLE', camera_params='800,640,360'))
pycolmap.match_sequential(db, pairing_options=pycolmap.SequentialPairingOptions(overlap=12, quadratic_overlap=False))
maps = pycolmap.incremental_mapping(db, img, out)
for k, r in maps.items():
    print(k, r.summary()); r.write(out)
    break

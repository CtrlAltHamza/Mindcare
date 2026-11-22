import sys
sys.path.insert(0, 'e:\\mindcare')
try:
    from backend.modules.audio_emotion.train_urdu_ser import load_backbone, extract_features
    print('SUCCESS: Both functions importable')
except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()
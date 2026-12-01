from pathlib import Path
p = Path("backend/modules/video_emotion.py")
c = p.read_text(encoding="utf-8")
o = "    try:`n        visual_reliability = float(vision.get(\"visual_reliability\", 0.0))`n    except (TypeError, ValueError):`n        return None`n    if not np.isfinite(visual_reliability) or visual_reliability < 0.0:`n        return None"
n = "    if \"visual_reliability\" in vision:`n        try:`n            visual_reliability = float(vision.get(\"visual_reliability\", 0.0))`n        except (TypeError, ValueError):`n            return None`n        if not np.isfinite(visual_reliability) or visual_reliability <= 0.0:`n            return None"
print("FixB2 applied" if o in c else "FixB2 NOT FOUND")
c = c.replace(o, n)
p.write_text(c, encoding="utf-8")

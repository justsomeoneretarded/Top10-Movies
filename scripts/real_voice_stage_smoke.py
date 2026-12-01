"""Real selected-voice technical smoke; source videos remain synthetic fixtures."""
import json
import os
from pathlib import Path
from scripts.stage_smoke import context, prepare
from movie_pipeline import production_stages as stages
from movie_pipeline.stage_voice import run
from movie_pipeline.core import duration, ffmpeg, save_json

ctx = context()
part = os.environ.get("PIPELINE_PART", "intro")
if part == "intro":
    prepare(ctx)
    script = stages.load_final(ctx)
    script["sections"][0]["paragraphs"] = [
        "A detective finds a body, then discovers the victim was still sending messages."]
    script["sections"][1]["paragraphs"] = [
        "Number two: The Night Agent.",
        "An emergency phone rings in a quiet basement office and pulls a young agent into a conspiracy."]
    script["sections"][2]["paragraphs"] = [
        "Number one: Reacher.",
        "A former military investigator arrives in a small town and gets arrested for a murder he did not commit."]
    script["sections"][3]["paragraphs"] = ["Like and subscribe for more recommendations."]
    stages.save_final(ctx, script)
else:
    stages.load_prepared(ctx)
    script = stages.load_final(ctx)
result = run(ctx, script, part, os.environ["VIDEO_TITLE"], os.environ["VIDEO_BRIEF"],
             os.environ["MOVIE_LIST"])
rows = result["paragraphs"]
assert rows and all(row["verified"] for row in rows)
for row in rows:
    audio = stages.verify_audio(row["audio"])
    ffmpeg("-xerror", "-i", audio, "-f", "null", "-")
report = {"kind": "actual-selected-voice-stage-smoke", "part": part,
          "model": "original", "reference": "Warguy",
          "paragraphs_strictly_verified": len(rows),
          "paced_seconds": round(sum(duration(stages.verify_audio(row["audio"])) for row in rows), 3),
          "script_sha256": result["script_sha256"], "voice_contract": result["voice_contract"],
          "paid_or_cloud_model_calls": 0,
          "does_not_measure": ["full production", "subjective voice quality", "film identity"]}
save_json(Path("real-voice-stage-report-"+part+".json"), report)
print(json.dumps(report), flush=True)

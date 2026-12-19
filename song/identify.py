"""Names the song in one audio file with ShazamIO and prints ONE line of JSON.

Called by songs.ts as:  song\\venv\\Scripts\\python.exe song\\identify.py <audio file>

Prints {"match": {...}} for a match, {"match": null} when nothing was recognised, or
{"error": "..."} when it could not even try. Exit code is 0 in all three cases: whether the
service answered is in the JSON, not the exit code. Nothing is stored or logged here.

ShazamIO talks to Shazam's own app endpoint without permission (it is not an official API), so
it can stop working whenever Shazam changes something.
"""
import asyncio
import json
import sys


def pick(track):
    album = None
    year = None
    for section in track.get("sections") or []:
        for item in section.get("metadata") or []:
            label = str(item.get("title", "")).lower()
            if label == "album" and not album:
                album = item.get("text")
            elif label == "released" and not year:
                year = str(item.get("text") or "")[-4:]
    link = (track.get("share") or {}).get("href") or track.get("url")
    return {
        "title": track.get("title"),
        "artist": track.get("subtitle"),
        "album": album,
        "year": year if year and year.isdigit() else None,
        "link": link if isinstance(link, str) and link.startswith("https://") else None,
    }


async def main(path):
    from shazamio import Shazam

    result = await asyncio.wait_for(Shazam().recognize(path), timeout=30)
    track = (result or {}).get("track")
    if not track or not track.get("title"):
        return {"match": None}
    return {"match": pick(track)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(json.dumps({"error": "usage: identify.py <audio file>"}))
        sys.exit(0)
    try:
        out = asyncio.run(main(sys.argv[1]))
    except asyncio.TimeoutError:
        out = {"error": "Shazam took too long to answer"}
    except Exception as exc:  # the library raises many kinds; the caller only needs the sentence
        out = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    print(json.dumps(out))

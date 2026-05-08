"""
main.py - Production Prototype CLI
Usage:
  python main.py --text "Road near my house has a huge pothole"
  python main.py --audio audio_input/complaint.wav
  python main.py --text "..." --top-k 5
  python main.py --demo
"""

import sys
import json
import argparse
import textwrap
from pathlib import Path
from datetime import datetime, timedelta


# ── Colour helpers (graceful fallback if terminal has no colour) ───────────
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    C = {
        "header": Fore.CYAN + Style.BRIGHT,
        "ok":     Fore.GREEN + Style.BRIGHT,
        "warn":   Fore.YELLOW + Style.BRIGHT,
        "err":    Fore.RED + Style.BRIGHT,
        "bold":   Style.BRIGHT,
        "reset":  Style.RESET_ALL
    }
except ImportError:
    C = {k: "" for k in ["header", "ok", "warn", "err", "bold", "reset"]}


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _priority_colour(label: str) -> str:
    if label == "High":
        return C["err"]
    if label == "Med":
        return C["warn"]
    return C["ok"]

def _eta_colour(days: float) -> str:
    if days <= 3:
        return C["err"]
    if days <= 7:
        return C["warn"]
    return C["ok"]

def _wrap(text: str, width: int = 70, indent: int = 4) -> str:
    return textwrap.fill(text, width=width, subsequent_indent=" " * indent)

def _resolution_date(days: float) -> str:
    target = datetime.now() + timedelta(days=days)
    return target.strftime("%d %b %Y")


# ═════════════════════════════════════════════════════════════════════════════
# Transcription (Whisper)
# ═════════════════════════════════════════════════════════════════════════════

def transcribe(audio_path: str, model_size: str = "base") -> str:
    """Transcribe audio using local Whisper. Raises on failure."""
    from train import transcribe_audio
    return transcribe_audio(audio_path, model_size=model_size)


# ═════════════════════════════════════════════════════════════════════════════
# Pretty-print result
# ═════════════════════════════════════════════════════════════════════════════

def print_result(result: dict, transcribed_text: str = None, original_input: str = ""):
    print()
    print(C["header"] + "╔══════════════════════════════════════════════════════════╗")
    print(C["header"] + "║        COMPLAINT AUTO-ROUTING SYSTEM — RESULT            ║")
    print(C["header"] + "╚══════════════════════════════════════════════════════════╝" + C["reset"])
    print()

    if transcribed_text:
        print(C["bold"] + "📢  TRANSCRIBED TEXT:" + C["reset"])
        print("    " + _wrap(transcribed_text))
        print()
    else:
        print(C["bold"] + "📝  COMPLAINT TEXT:" + C["reset"])
        print("    " + _wrap(original_input))
        print()

    # Priority
    prio = result["priority"]
    pc = _priority_colour(prio["label"])
    print(C["bold"] + "🚨  PREDICTED PRIORITY:" + C["reset"],
          pc + prio["label"] + C["reset"])
    probs = prio["probabilities"]
    print(f"    High: {probs.get('High', 0):.0%}  |  "
          f"Med: {probs.get('Med', 0):.0%}  |  "
          f"Low: {probs.get('Low', 0):.0%}")
    print()

    # ETA
    eta = result["eta"]
    ec = _eta_colour(eta["estimated_days"])
    print(C["bold"] + "⏱   ESTIMATED RESOLUTION TIME:" + C["reset"],
          ec + f"{eta['estimated_days']} days  ({eta['label']})" + C["reset"])
    print(f"    Target Date: {_resolution_date(eta['estimated_days'])}")
    print()

    # Officer
    officer = result["assigned_officer"]
    print(C["bold"] + "👮  ASSIGNED OFFICER:" + C["reset"])
    print(f"    Name       : {officer['name']}  [{officer['id']}]")
    print(f"    Department : {officer['department']}")
    print(f"    Match Score: {officer['match_score']:.4f}")
    print()

    # Similar cases
    similar = result["similar_past_cases"]
    print(C["bold"] + f"🔍  TOP {len(similar)} SIMILAR PAST CASES:" + C["reset"])
    if not similar:
        print("    No similar cases found.")
    else:
        for i, case in enumerate(similar, 1):
            pc2 = _priority_colour(case["priority"])
            print(f"\n    [{i}] {case['id']}  |  "
                  + pc2 + case["priority"] + C["reset"]
                  + f"  |  {case['category'].title()}  |  resolved in {case['resolved_in']}"
                  + f"  |  similarity: {case['similarity']:.4f}")
            print("         " + _wrap(case["text"], width=65, indent=9))

    print()
    print(C["header"] + "─" * 62 + C["reset"])


# ═════════════════════════════════════════════════════════════════════════════
# Build JSON output
# ═════════════════════════════════════════════════════════════════════════════

def build_json_output(result: dict, transcribed_text: str = None,
                      original_input: str = "") -> dict:
    out = {}
    if transcribed_text:
        out["Transcribed_Text"] = transcribed_text
    else:
        out["Input_Text"] = original_input

    out["Assigned_Officer"] = {
        "ID":         result["assigned_officer"]["id"],
        "Name":       result["assigned_officer"]["name"],
        "Department": result["assigned_officer"]["department"],
        "Match_Score": result["assigned_officer"]["match_score"]
    }
    out["Predicted_Priority"] = {
        "Label":         result["priority"]["label"],
        "Probabilities": result["priority"]["probabilities"]
    }
    out["Estimated_Resolution_Time"] = {
        "Days":        result["eta"]["estimated_days"],
        "Label":       result["eta"]["label"],
        "Target_Date": _resolution_date(result["eta"]["estimated_days"])
    }
    out["Similar_Past_Cases"] = result["similar_past_cases"]
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Demo mode
# ═════════════════════════════════════════════════════════════════════════════

DEMO_COMPLAINTS = [
    "The road near my house has huge potholes that damaged my car yesterday.",
    "Bijli kal raat se nahi aa rahi, pure mohalle mein andhera hai.",   # Hindi
    "Sewage overflow on main road near bus stand is causing serious health problems.",
    "Group of men harassing women near the metro station every evening.",
    "Factory emitting black smoke at night violating pollution norms."
]

def run_demo(top_k: int = 3):
    from engine import route_complaint

    print(C["header"] + "\n🚀  DEMO MODE — Running 5 sample complaints\n" + C["reset"])
    for i, text in enumerate(DEMO_COMPLAINTS, 1):
        print(C["bold"] + f"\n{'='*62}\n  Demo {i}/{len(DEMO_COMPLAINTS)}\n{'='*62}" + C["reset"])
        result = route_complaint(text, top_k_similar=top_k)
        print_result(result, original_input=text)
        json_out = build_json_output(result, original_input=text)
        print(C["bold"] + "\n📄  JSON Output:" + C["reset"])
        print(json.dumps(json_out, indent=2, ensure_ascii=False))


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Complaint Auto-Routing System — Offline AI/ML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
          Examples:
            python main.py --text "Pothole on MG Road damaged my vehicle"
            python main.py --audio audio_input/complaint.wav
            python main.py --text "..." --top-k 5 --json-only
            python main.py --demo
        """)
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text",  "-t", type=str, help="Complaint text (string)")
    group.add_argument("--audio", "-a", type=str, help="Path to audio file (.wav/.mp3)")
    group.add_argument("--demo",  "-d", action="store_true",
                       help="Run 5 demo complaints")

    parser.add_argument("--top-k",     type=int, default=3,
                        help="Number of similar cases to retrieve (default: 3)")
    parser.add_argument("--json-only", action="store_true",
                        help="Print only the JSON output (for piping)")
    parser.add_argument("--whisper-model", type=str, default="base",
                        choices=["tiny", "base", "small", "medium"],
                        help="Whisper model size (default: base)")
    parser.add_argument("--save-json", type=str, default=None,
                        help="Save JSON output to this file path")
    return parser.parse_args()


def main():
    args = parse_args()

    # Check models exist
    if not (Path("models") / "priority_clf.pkl").exists():
        print(C["err"] + "[ERROR] Models not found. Run 'python train.py' first." + C["reset"])
        sys.exit(1)

    from engine import route_complaint

    # ── Demo ──────────────────────────────────────────────────────────────
    if args.demo:
        run_demo(top_k=args.top_k)
        return

    # ── Audio input ───────────────────────────────────────────────────────
    transcribed_text = None
    if args.audio:
        audio_path = Path(args.audio)
        if not audio_path.exists():
            print(C["err"] + f"[ERROR] Audio file not found: {audio_path}" + C["reset"])
            sys.exit(1)
        print(C["bold"] + f"[main] Processing audio: {audio_path}" + C["reset"])
        transcribed_text = transcribe(str(audio_path), model_size=args.whisper_model)
        complaint_text = transcribed_text
    elif args.text:
        complaint_text = args.text
    else:
        print(C["err"] + "[ERROR] Provide --text, --audio, or --demo." + C["reset"])
        sys.exit(1)

    if not complaint_text.strip():
        print(C["err"] + "[ERROR] Complaint text is empty." + C["reset"])
        sys.exit(1)

    # ── Route ─────────────────────────────────────────────────────────────
    result = route_complaint(complaint_text, top_k_similar=args.top_k)
    json_out = build_json_output(result, transcribed_text=transcribed_text,
                                 original_input=complaint_text)

    # ── Output ────────────────────────────────────────────────────────────
    if args.json_only:
        print(json.dumps(json_out, indent=2, ensure_ascii=False))
    else:
        print_result(result, transcribed_text=transcribed_text,
                     original_input=complaint_text)
        print(C["bold"] + "\n📄  Full JSON Output:" + C["reset"])
        print(json.dumps(json_out, indent=2, ensure_ascii=False))

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(json_out, f, indent=2, ensure_ascii=False)
        print(C["ok"] + f"\n[main] JSON saved → {out_path}" + C["reset"])


if __name__ == "__main__":
    main()
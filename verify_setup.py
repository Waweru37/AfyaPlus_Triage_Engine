# verify_setup.py - confirm the environment is ready before any model call.
import importlib
import os

from dotenv import load_dotenv

load_dotenv()

print("=== Package check ===")
for name in ["openai", "httpx", "dotenv"]:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "installed")
        print(f"OK   {name}: {version}")
    except ImportError as e:
        print(f"FAIL {name}: {e}")

print("\n=== Key check ===")
th = os.getenv("TOKENHARBOR_API_KEY")
orv = os.getenv("OPENROUTER_API_KEY")
print("Token Harbor key:", "set" if th else "MISSING")
print("OpenRouter key:  ", "set" if orv else "MISSING")
if not th and not orv:
    print("\nNo provider key found. Offline parts still run; model calls will be skipped.")

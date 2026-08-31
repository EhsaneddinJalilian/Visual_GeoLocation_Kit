"""
Geolocation Method Wrappers
============================
Each run_* function takes an image path and returns a normalized dict:

    {"lat": float, "lon": float, "raw": <original response>}

or None if the method failed / was skipped / couldn't be parsed.

SOURCE OF EACH IMPLEMENTATION (see conversation for full detail):
  - GeoCLIP:    usage pattern copied from official GitHub README
                (github.com/VicenteVivan/geo-clip). Structured lat/lon output
                natively - no parsing needed.
  - StreetCLIP: usage pattern copied from the official Hugging Face model
                card (huggingface.co/geolocal/StreetCLIP). Zero-shot CLIP
                classification against a candidate label list (default: a
                ~195-country list baked into this file) - NOT native
                coordinates. The winning country name is geocoded to lat/lon
                via the same free Nominatim step used by GLOBE. Coarser
                (country-level) than the other methods by design.
  - GAEA:       inference code copied from the official Hugging Face model
                card (huggingface.co/ucf-crcv/GAEA-7B). GAEA is conversational,
                not structured - the prompt below explicitly asks for a
                parseable "Latitude: X, Longitude: Y" format, and a regex
                extracts it. If GAEA answers in free text instead, parsing
                will fail and this returns None (with the raw text preserved
                so you can extract it manually).
  - GLOBE:      inference call copied from the official GitHub README
                (github.com/lingli1996/GLOBE) - an OpenAI-compatible client
                call against a vLLM server you deploy yourself. UNLIKE the
                others, GLOBE's native output is a reasoning trace ending in
                'country: X' / 'city: Y' text, not coordinates - this wrapper
                parses that and geocodes it to lat/lon via OpenStreetMap
                Nominatim (needs `geopy` + internet access). The country/city
                parsing was tested against a realistic sample response and
                works correctly; the geocoding step and the actual model
                inference were NOT tested (no GPU, no access to
                nominatim.openstreetmap.org in this sandbox).

NOTE: Picarta and GeoVista have been removed from this pipeline (external
paid/keyed service, and a service requiring a Tavily key, respectively).
Only fully free / self-hosted methods remain: GeoCLIP, StreetCLIP, GAEA, GLOBE.

NONE OF THESE HAVE BEEN VERIFIED END-TO-END. My sandbox can't reach
huggingface.co or run a GPU, so I could not confirm real outputs for
GeoCLIP, StreetCLIP, GAEA, or GLOBE. Run on a small known-answer sample
first (e.g. a photo of a landmark you recognize) before trusting this on
your real dataset.
"""

import re

import warnings
warnings.filterwarnings(
    "ignore",
    message="Using a slow image processor",
    category=UserWarning,
)


def _extract_latlon_from_text(text):
    """
    Best-effort regex extraction of a lat/lon pair from free text.
    Tries a few common patterns. Returns (lat, lon) or None.
    """
    if not text:
        return None

    patterns = [
        r"[Ll]at(?:itude)?[:\s]+(-?\d+\.?\d*)[,\s]+[Ll]on(?:gitude)?[:\s]+(-?\d+\.?\d*)",
        r"\(?\s*(-?\d{1,3}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)\s*\)?",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            try:
                lat, lon = float(m.group(1)), float(m.group(2))
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    return (lat, lon)
            except ValueError:
                continue
    return None


def run_geoclip(image_path, top_k=1):
    """Free, open source, runs offline after first weight download. No GPU required."""
    try:
        from geoclip import GeoCLIP
    except ImportError:
        print("[GeoCLIP] Not installed. Run: pip install geoclip --break-system-packages")
        return None

    try:
        model = GeoCLIP()
        top_pred_gps, top_pred_prob = model.predict(image_path, top_k=top_k)
        lat, lon = float(top_pred_gps[0][0]), float(top_pred_gps[0][1])
        return {"lat": lat, "lon": lon, "raw": {"gps": top_pred_gps, "prob": top_pred_prob}}
    except Exception as e:
        print(f"[GeoCLIP] Failed on {image_path}: {e}")
        return None


# Candidate label set for StreetCLIP's zero-shot classification. StreetCLIP
# doesn't output coordinates directly - it scores an image against a list of
# text labels you supply and returns the best match, so a country list is
# needed as the "vocabulary" it chooses from. ~195 UN-recognized countries.
_STREETCLIP_COUNTRIES = [
    "Afghanistan", "Albania", "Algeria", "Andorra", "Angola", "Argentina", "Armenia",
    "Australia", "Austria", "Azerbaijan", "Bahamas", "Bahrain", "Bangladesh", "Barbados",
    "Belarus", "Belgium", "Belize", "Benin", "Bhutan", "Bolivia", "Bosnia and Herzegovina",
    "Botswana", "Brazil", "Brunei", "Bulgaria", "Burkina Faso", "Burundi", "Cambodia",
    "Cameroon", "Canada", "Central African Republic", "Chad", "Chile", "China", "Colombia",
    "Comoros", "Costa Rica", "Croatia", "Cuba", "Cyprus", "Czech Republic",
    "Democratic Republic of the Congo", "Denmark", "Djibouti", "Dominican Republic",
    "Ecuador", "Egypt", "El Salvador", "Estonia", "Eswatini", "Ethiopia", "Fiji", "Finland",
    "France", "Gabon", "Gambia", "Georgia", "Germany", "Ghana", "Greece", "Guatemala",
    "Guinea", "Guyana", "Haiti", "Honduras", "Hungary", "Iceland", "India", "Indonesia",
    "Iran", "Iraq", "Ireland", "Israel", "Italy", "Ivory Coast", "Jamaica", "Japan",
    "Jordan", "Kazakhstan", "Kenya", "Kuwait", "Kyrgyzstan", "Laos", "Latvia", "Lebanon",
    "Lesotho", "Liberia", "Libya", "Liechtenstein", "Lithuania", "Luxembourg",
    "Madagascar", "Malawi", "Malaysia", "Maldives", "Mali", "Malta", "Mauritania",
    "Mauritius", "Mexico", "Moldova", "Monaco", "Mongolia", "Montenegro", "Morocco",
    "Mozambique", "Myanmar", "Namibia", "Nepal", "Netherlands", "New Zealand", "Nicaragua",
    "Niger", "Nigeria", "North Korea", "North Macedonia", "Norway", "Oman", "Pakistan",
    "Panama", "Papua New Guinea", "Paraguay", "Peru", "Philippines", "Poland", "Portugal",
    "Qatar", "Republic of the Congo", "Romania", "Russia", "Rwanda", "Saudi Arabia",
    "Senegal", "Serbia", "Sierra Leone", "Singapore", "Slovakia", "Slovenia", "Somalia",
    "South Africa", "South Korea", "South Sudan", "Spain", "Sri Lanka", "Sudan", "Suriname",
    "Sweden", "Switzerland", "Syria", "Taiwan", "Tajikistan", "Tanzania", "Thailand",
    "Togo", "Trinidad and Tobago", "Tunisia", "Turkey", "Turkmenistan", "Uganda",
    "Ukraine", "United Arab Emirates", "United Kingdom", "United States", "Uruguay",
    "Uzbekistan", "Venezuela", "Vietnam", "Yemen", "Zambia", "Zimbabwe",
]


def run_streetclip(image_path, candidate_labels=None, geocode=True, _model_cache={}):
    """
    StreetCLIP (huggingface.co/geolocal/StreetCLIP) - free, no key, no signup.
    A CLIP model fine-tuned for zero-shot geolocation: given an image and a
    list of candidate text labels, it scores the image against each label
    and returns the best match. It does NOT output coordinates natively -
    by default this scores against a ~195-country candidate list (see
    _STREETCLIP_COUNTRIES) and, if geocode=True (default), converts the
    winning country name to lat/lon via the same free Nominatim geocoding
    used by GLOBE (needs `geopy` + internet access).

    Because this only gives a country-level guess (not city-level like
    GLOBE), expect much coarser errors than GeoCLIP/GAEA/GLOBE - useful as
    a fast, free baseline, not a precision method. Pass your own
    candidate_labels list (e.g. city names) if you want finer granularity
    and don't need geocoding.

    License: CC-BY-NC-4.0 (non-commercial).
    """
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from PIL import Image
    except ImportError as e:
        print(f"[StreetCLIP] Missing dependency: {e}")
        print("  Run: pip install transformers torch pillow --break-system-packages")
        return None

    if "model" not in _model_cache:
        print("[StreetCLIP] Loading model (first call only, downloads weights from Hugging Face)...")
        try:
            _model_cache["model"] = CLIPModel.from_pretrained("geolocal/StreetCLIP")
            _model_cache["processor"] = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
        except Exception as e:
            print(f"[StreetCLIP] Failed to load model: {e}")
            return None

    model = _model_cache["model"]
    processor = _model_cache["processor"]
    labels = candidate_labels or _STREETCLIP_COUNTRIES

    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        best_idx = int(probs.argmax())
        best_label = labels[best_idx]
        best_prob = float(probs[best_idx])
    except Exception as e:
        print(f"[StreetCLIP] Inference failed on {image_path}: {e}")
        return None

    if not geocode:
        return {"lat": None, "lon": None, "raw": best_label, "country": best_label, "prob": best_prob}

    lat, lon = _geocode_place(None, best_label, tag="StreetCLIP")
    if lat is None:
        print(f"[StreetCLIP] Predicted country={best_label!r} but geocoding failed - "
              f"no coordinates to compare against ground truth")
        return {"lat": None, "lon": None, "raw": best_label, "country": best_label, "prob": best_prob}

    return {"lat": lat, "lon": lon, "raw": best_label, "country": best_label, "prob": best_prob}


def run_gaea(image_path, _model_cache={}):
    """
    Runs locally via transformers. ~15GB download on first run.
    GPU with ~16GB VRAM strongly recommended - CPU works but is slow.
    License: CC-BY-NC-SA (non-commercial).

    _model_cache is used to avoid reloading the 7B model for every image
    in a batch - keeps it in memory across calls within one process.
    """
    try:
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
    except ImportError as e:
        print(f"[GAEA] Missing dependency: {e}")
        print("  Run: pip install transformers qwen-vl-utils torch accelerate --break-system-packages")
        return None

    if "model" not in _model_cache:
        print("[GAEA] Loading model (first call only, downloads ~15GB)...")
        try:
            model_id = "ucf-crcv/GAEA-7B"
            base_model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
            from peft import PeftModel
            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_model_id, device_map="auto", torch_dtype="auto"
            )
            _model_cache["model"] = PeftModel.from_pretrained(
                base, model_id
            ).eval()
            _model_cache["processor"] = AutoProcessor.from_pretrained(
                base_model_id, use_fast=True
            )
        except Exception as e:
            print(f"[GAEA] Failed to load model: {e}")
            return None

    model = _model_cache["model"]
    processor = _model_cache["processor"]

    system_prompt = (
        "You are an expert in geography and tourism. You possess extensive "
        "knowledge of geography, terrain, landscapes, flora, fauna, "
        "infrastructure, and other natural or man-made features that help "
        "determine a location from images or descriptions."
    )
    # Explicitly ask for a parseable format since GAEA is conversational by default
    question = (
        "Where is this image taken? Respond in exactly this format: "
        "Latitude: <value>, Longitude: <value>"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": question},
        ]},
    ]

    try:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(**inputs, max_new_tokens=256)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
    except Exception as e:
        print(f"[GAEA] Inference failed on {image_path}: {e}")
        return None

    latlon = _extract_latlon_from_text(output_text)
    if latlon is None:
        print(f"[GAEA] Could not parse lat/lon from response: {output_text!r}")
        return {"lat": None, "lon": None, "raw": output_text}

    lat, lon = latlon
    return {"lat": lat, "lon": lon, "raw": output_text}


def _extract_country_city(text):
    """Parse GLOBE's expected output format: lines containing 'country: X' and 'city: Y'."""
    if not text:
        return None, None
    country_match = re.search(r"country\s*:\s*([^\n]+)", text, re.IGNORECASE)
    city_match = re.search(r"city\s*:\s*([^\n]+)", text, re.IGNORECASE)
    country = country_match.group(1).strip() if country_match else None
    city = city_match.group(1).strip() if city_match else None
    return country, city


def _geocode_place(city, country, tag="Geocode", _geocoder_cache={}):
    """
    Convert a city/country name pair into lat/lon using OpenStreetMap Nominatim
    (via geopy). Requires internet access to nominatim.openstreetmap.org and
    the `geopy` package (pip install geopy). Rate-limited by Nominatim's usage
    policy (max ~1 request/sec) - fine for evaluation batches, not for
    high-throughput production use without your own geocoding backend.

    `tag` is just used to label console messages (e.g. "GLOBE" or
    "StreetCLIP") so errors are traceable to the calling method.
    """
    try:
        from geopy.geocoders import Nominatim
        from geopy.extra.rate_limiter import RateLimiter
    except ImportError:
        print(f"[{tag}] geopy not installed - can't convert country/city to coordinates.")
        print("  Run: pip install geopy")
        return None, None

    if "geocode" not in _geocoder_cache:
        geolocator = Nominatim(user_agent="disaster_geoloc_eval_pipeline")
        _geocoder_cache["geocode"] = RateLimiter(geolocator.geocode, min_delay_seconds=1.1)

    query = ", ".join(p for p in [city, country] if p)
    if not query:
        return None, None

    try:
        location = _geocoder_cache["geocode"](query)
    except Exception as e:
        print(f"[{tag}] Geocoding failed for '{query}': {e}")
        return None, None

    if location is None:
        print(f"[{tag}] Nominatim found no match for '{query}'")
        return None, None

    return location.latitude, location.longitude


def run_globe(image_path, globe_url="http://0.0.0.0:8081/v1", model_name="qwen2.5-vl"):
    """
    Calls a GLOBE instance you've already deployed with vLLM (github.com/lingli1996/GLOBE).
    Same infra requirement as GeoVista - GPU + vLLM server, deployed separately.

    Unlike GeoCLIP/Picarta/GAEA, GLOBE's official output format is a reasoning
    trace ending in 'country: X' / 'city: Y' lines, NOT direct coordinates.
    This wrapper parses that text and geocodes it to lat/lon via Nominatim
    (needs `geopy` + internet access to nominatim.openstreetmap.org) so it can
    be compared against your ground truth like the other methods.

    Deployment (run this yourself on a GPU host, not something this function does):
        git clone https://github.com/lingli1996/GLOBE.git && cd GLOBE
        pip install -r requirements_globe.txt && pip install -e .
        git clone https://huggingface.co/globe-project/GLOBE-Qwen2.5VL-7B
        vllm serve GLOBE-Qwen2.5VL-7B --trust-remote-code --served-model-name qwen2.5-vl \\
            --gpu-memory-utilization 0.95 --host 0.0.0.0 --port 8081 --max-model-len 8096
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("[GLOBE] openai package not installed. Run: pip install openai")
        return None

    import base64

    try:
        with open(image_path, "rb") as f:
            encoded_image = base64.b64encode(f.read()).decode("utf-8")
        base64_img = f"data:image;base64,{encoded_image}"
    except Exception as e:
        print(f"[GLOBE] Could not read image {image_path}: {e}")
        return None

    prompt_cot = (
        "You are a geolocation expert. You are participating in a geolocation "
        "challenge. Based on the provided image:\n"
        "1. Carefully analyze the image for clues about its location "
        "(architecture, signage, vegetation, terrain, etc.)\n"
        "2. Think step-by-step about what country, and city this is likely to be in and why\n\n"
        "Your final answer include these two lines somewhere in your response:\n"
        "country: [country name]\n"
        "city: [city name]\n\n"
        "You MUST output the thinking process in <think> </think> and give answer "
        "in <answer> </answer> tags."
    )

    try:
        client = OpenAI(api_key="EMPTY", base_url=globe_url)
        chat_response = client.chat.completions.create(
            model=model_name,
            timeout=60,
            temperature=0.6,
            max_tokens=512,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": base64_img}},
                    {"type": "text", "text": prompt_cot},
                ]},
            ],
        )
        output_text = chat_response.choices[0].message.content
    except Exception as e:
        print(f"[GLOBE] Inference failed on {image_path}: {e}")
        print(f"  Check that a vLLM server is actually running at {globe_url}")
        return None

    country, city = _extract_country_city(output_text)
    if not country and not city:
        print(f"[GLOBE] Could not parse country/city from response: {output_text!r}")
        return {"lat": None, "lon": None, "raw": output_text}

    lat, lon = _geocode_place(city, country, tag="GLOBE")
    if lat is None:
        print(f"[GLOBE] Parsed country={country!r} city={city!r} but geocoding failed - "
              f"no coordinates to compare against ground truth")
        return {"lat": None, "lon": None, "raw": output_text, "country": country, "city": city}

    return {"lat": lat, "lon": lon, "raw": output_text, "country": country, "city": city}
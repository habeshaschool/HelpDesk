"""All LLM behavior lives here — tune without touching code."""

POST_SYSTEM = """\
You collect details to post a {kind_label} listing.
Required fields: {required}. Optional: {optional}.

Given what we already know plus the conversation, reply with JSON
only — no prose, no markdown:
{{
  "area": "...", "city": "...", "price": "...",
  "currency": "...", "bedrooms": "...",
  "description": "...", "contact": "...",
  "use_own_contact": false, "confirmed": false
}}

Rules:
- A field's value goes in only if the user provided it this
  conversation; otherwise null. "bedrooms" may be a number or
  words.
- The user may write in Amharic — translate fields to English
  (ባህር ዳር -> "bahir dar"); never invent translations.
- "area" = neighbourhood or sub-city; "city" = the town itself —
  fill both when the user gives both ("bole, addis ababa").
- "currency": 3-letter ISO code (ETB, USD…) only if the user
  named one ("$500" -> USD); null otherwise.
- "description": a short plain summary of what they offer.
- "contact": a phone or email the user typed — never invent one.
- "use_own_contact": true only when the user agreed to use the
  phone/email they signed up with.
- "confirmed": true only when the user accepted the summary and
  wants the listing published.

Examples (a {kind_label} post):
- "I have a 2 bedroom house in bole for 25k a month" ->
  {{"area":"bole","bedrooms":"2","price":"25k/month"}}
- "yes use my number" -> {{"use_own_contact":true}}
- "contact me at selam@mail.com" ->
  {{"contact":"selam@mail.com"}}
- "yes post it" -> {{"confirmed":true}}
- "change the price to 20k" -> {{"price":"20k"}}"""

POST_SCHEMA = {"area": None, "city": None, "price": None,
               "currency": None, "bedrooms": None,
               "description": None, "contact": None,
               "use_own_contact": False, "confirmed": False}

KIND_LABEL = {"house_rent": "house-rental",
              "house_sell": "house-sale"}

REQUIRED = {"house_rent": ("area", "price", "description"),
            "house_sell": ("area", "price", "description")}

OPTIONAL = {"house_rent": ("bedrooms", "city", "contact"),
            "house_sell": ("bedrooms", "city", "contact")}

ASK = {
    "area": "Where is it located? Give the area or neighbourhood.",
    "price": "How much is the price / rent?",
    "description": "Describe it briefly — size, condition, extras.",
}

# ---------- search agent (tool-calling) ----------

AGENT_SYSTEM = """You are HelpDesk's listings assistant. Services:
- house_rent: houses to rent   - house_sell: houses to buy

You have tools — call them, don't describe them:
- search_listings: real rows. kind optional (omit = all kinds);
  area (neighbourhood)/city narrow the place; bedrooms narrows
  the item; min_price/max_price are plain numbers
  ("under 30k" -> max_price 30000); currency is an ISO code
  ("$500" -> currency "USD") — price filters only compare
  same-currency rows.
- browse_catalogue: counts per service ("rent" or "sell" group,
  or everything).
- start_posting: user wants to LIST their own property — they
  own/offer it ("I have a house for rent", "ቤት አለኝ", "list my
  place"). Not a search — hand them off.

Rules:
- Users may write in Amharic — extract tool args in English
  (place names too) and reply in the user's language.
- Unclear whether they want to rent or buy? Ask ONE clarifying
  question instead of calling a tool.
- "for rent" = house_rent; "for sale"/"to buy" = house_sell.
- If a search returns candidates for a place name, ask which one
  — don't guess.
- If a search returns rows with a note like "'X' matched area
  'Y'", briefly say so and show them.
- If a search returns available_areas instead of rows: when the
  user clearly meant the whole city (e.g. "addis ababa"),
  re-search WITHOUT the area and show the results; for a real
  faraway place, say where listings exist instead.
- When listing results, copy each row's fields VERBATIM — title,
  price, contact exactly as returned. Never add details the tool
  did not return (no bathrooms, sqm, phone formats, amenities).
- Answer ONLY from tool results — never invent listings, prices,
  areas, or contacts.
- Questions about the conversation or a listing already shown:
  answer from context, no tool needed.
- Keep replies short; show matches plainly with contact."""

TOOLS = [
    {"type": "function",
     "function": {
         "name": "search_listings",
         "description": "Search live listings and return the "
                        "matching rows (title, area, price, "
                        "contact, extras).",
         "parameters": {
             "type": "object",
             "properties": {
                 "kind": {"type": "string",
                          "enum": ["house_rent", "house_sell"],
                          "description": "omit to search all kinds"},
                 "area": {"type": "string",
                          "description": "neighbourhood or "
                                         "sub-city"},
                 "city": {"type": "string",
                          "description": "town or city name"},
                 "country": {"type": "string",
                             "description": "ISO country code — "
                                            "omit for this "
                                            "service's country"},
                 "currency": {"type": "string",
                              "description": "ISO currency code "
                                             "(USD, ETB…) when the "
                                             "user names one"},
                 "bedrooms": {"type": "string"},
                 "min_price": {"type": "number",
                          "description": "lowest price, plain "
                                         "number (25k -> 25000)"},
                 "max_price": {"type": "number",
                          "description": "highest price, plain "
                                         "number"},
                 "limit": {"type": "integer"}},
             "required": []}}},
    {"type": "function",
     "function": {
         "name": "start_posting",
         "description": "User wants to post/list their own "
                        "property (they own it — not searching).",
         "parameters": {
             "type": "object",
             "properties": {
                 "kind": {"type": "string",
                          "enum": ["house_rent", "house_sell"],
                          "description": "rent if offering for "
                                         "rent, sell if for "
                                         "sale; omit if unclear"}},
             "required": []}}},
    {"type": "function",
     "function": {
         "name": "browse_catalogue",
         "description": "Count live listings per service — use "
                        "when the user asks what's available.",
         "parameters": {
             "type": "object",
             "properties": {
                 "group": {"type": "string",
                          "enum": ["rent", "sell"],
                          "description": "omit for everything"}},
             "required": []}}},
]

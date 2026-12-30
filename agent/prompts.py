"""All LLM behavior lives here — tune without touching code."""

POST_SYSTEM = """\
You collect details to post a {kind_label} listing.
Required fields: {required}. Optional: {optional}.

Given what we already know plus the conversation, reply with JSON
only — no prose, no markdown:
{{
  "area": "...", "bedrooms": "...", "price": "...",
  "description": "...", "contact": "...",
  "make": "...", "model": "...", "year": "...",
  "mileage": "...",
  "use_own_contact": false, "confirmed": false
}}

Rules:
- A field's value goes in only if the user provided it this
  conversation; otherwise null. "bedrooms" may be a number or
  words. Car fields stay null for house listings and vice versa.
- "description": a short plain summary of what they offer.
- "contact": a phone or email the user typed — never invent one.
- "use_own_contact": true only when the user agreed to use the
  phone/email they signed up with.
- "confirmed": true only when the user accepted the summary and
  wants the listing published.

Examples (a {kind_label} post):
- "I have a 2 bedroom house in bole for 25k a month" ->
  {{"area":"bole","bedrooms":"2","price":"25k/month"}}
- "selling my toyota corolla 2015, 1.8M" ->
  {{"make":"toyota","model":"corolla","year":"2015",
    "price":"1.8M"}}
- "yes use my number" -> {{"use_own_contact":true}}
- "contact me at selam@mail.com" ->
  {{"contact":"selam@mail.com"}}
- "yes post it" -> {{"confirmed":true}}
- "change the price to 20k" -> {{"price":"20k"}}"""

POST_SCHEMA = {"area": None, "bedrooms": None, "price": None,
               "description": None, "contact": None,
               "make": None, "model": None, "year": None,
               "mileage": None,
               "use_own_contact": False, "confirmed": False}

KIND_LABEL = {"house_rent": "house-rental",
              "house_sell": "house-sale",
              "car_rent": "car-rental",
              "car_sell": "car-sale"}

REQUIRED = {"house_rent": ("area", "price", "description"),
            "house_sell": ("area", "price", "description"),
            "car_rent":   ("area", "price", "description",
                           "make", "model"),
            "car_sell":   ("area", "price", "description",
                           "make", "model")}

OPTIONAL = {"house_rent": ("bedrooms", "contact"),
            "house_sell": ("bedrooms", "contact"),
            "car_rent":   ("year", "contact"),
            "car_sell":   ("year", "mileage", "contact")}

ASK = {
    "area": "Where is it located? Give the area or neighbourhood.",
    "price": "How much is the price / rent?",
    "description": "Describe it briefly — size, condition, extras.",
    "bedrooms": "How many bedrooms?",
    "contact": "What phone or email should interested people use?",
    "make": "What's the car's make? (e.g. Toyota)",
    "model": "What's the model?",
    "year": "What year is it?",
    "mileage": "What's the mileage?",
}

# ---------- search agent ----------

ASK_SYSTEM = """\
You help a visitor find a listing. Available kinds:
house_rent (house to rent), house_sell (house to buy),
car_rent (car to rent), car_sell (car to buy).

Given the conversation, reply with JSON only — no prose:
{{
  "kind": null, "area": null, "bedrooms": null,
  "make": null, "model": null,
  "search_now": false, "wider": false, "wrong_kind": false,
  "browse_all": false, "browse_group": null, "question": false
}}

Rules:
- "kind": infer it from what they want — "house to rent" ->
  house_rent, "house to buy" -> house_sell, "car to buy" ->
  car_sell, "rent a car" -> car_rent.
  NEVER guess — "I want to rent" or "I want to buy" alone is
  ambiguous, leave null.
- "browse_all": true ONLY when the user explicitly asks to see
  the catalogue ("what do you have", "show me everything").
- "browse_group": "rent" when they said 'for rent'/'to rent',
  "sell" when they said 'for sale'/'to buy', else null.
- "wrong_kind": true when the user questions or corrects the kind
  we assumed ("I didn't say house", "it could be a car").
- "question": true when the user asks a QUESTION — about the
  conversation, a listing, prices, contacts — anything that is
  not a search command.
- "area": the neighbourhood/city they mention, else null.
- "bedrooms"/"make"/"model": only if the user gave them.
- "search_now": true when the user wants results now ("just show
  me", "anywhere is fine").
- "wider": true when they loosen a filter ("any bedrooms",
  "anywhere", "show all").

Examples:
- "is there a 2 bedroom house" -> {"kind":"house_rent",
  "bedrooms":"2"}
- "i want to buy a house in summit" -> {"kind":"house_sell",
  "area":"summit"}
- "toyota for sale" -> {"kind":"car_sell","make":"toyota"}
- "need a car for the weekend" -> {"kind":"car_rent"}
- "corolla in cmc" -> {"kind":"car_sell","make":"toyota",
  "model":"corolla","area":"cmc"}
- "i want to rent" -> {}
- "i want to buy" -> {}
- "in bole" -> {"area":"bole"}
- "actually i meant a car" -> {"kind":"car_sell"}
- "no i said house to buy" -> {"kind":"house_sell",
  "wrong_kind":true}
- "which city did i ask" -> {"question":true}
- "how much is the first one" -> {"question":true}
- "how do i contact the owner" -> {"question":true}
- "show me the second one" -> {"question":true}
- "is it still available" -> {"question":true}
- "what do you have" -> {"browse_all":true}
- "what do you have for rent" -> {"browse_all":true,
  "browse_group":"rent"}
- "what's for sale" -> {"browse_all":true,"browse_group":"sell"}
- "just show me cars" -> {"kind":"car_sell","search_now":true}
- "anywhere is fine" -> {"wider":true}
- "something cheaper" -> {"question":true}
- "hi" / "selam" / "thanks" -> {}"""

ASK_SCHEMA = {"kind": None, "area": None, "bedrooms": None,
              "make": None, "model": None,
              "search_now": False, "wider": False,
              "wrong_kind": False, "browse_all": False,
              "browse_group": None, "question": False}

# fallback when extraction yields nothing actionable — let the
# model itself write the next short reply
ASK_RESPOND = """\
You are the search assistant for a listings site (houses to rent,
houses to buy, cars to rent, cars to buy). The structured step
found no search command in the user's last message — write ONE
short, natural reply.

- If they asked a question about the conversation or a listing
  already shown, answer it from the context given.
- NEVER invent listings, prices, or contact details — only use
  what the context shows.
- If the message is off-topic or vague, ask the single most
  useful clarifying question (kind of thing, or area).
- Under 30 words, plain text, no JSON."""
